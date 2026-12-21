"""Replay a held-out six-policy panel before observing any cycle outcomes."""

import importlib
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears.cycle_picker import CyclePicker, shapes


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("revision_transfer")


def test_common_budgets_and_coordinates(study):
    data, x = study.recover(Path("reports"))
    assert (
        study.fingerprint(data)
        == "54868cc0e383ba48d396b5755f4210a4ed4c56eb838bfb4fde50b02a9e918a77"
    )
    req = data["requests"]
    assert len(req) == 192
    assert len({q["id"] for q in req}) == 192
    spec = data["settings"]["test"]
    assert all(len(set(q["choices"].values())) == len(x[q["id"]]) for q in req)
    assert all(len(q["choices"]) == 6 * 5 for q in req)
    assert [data["short"][k]["passed"] for k in spec["proposals"]] == [34, 30, 32, 34, 34, 34]
    grids = study.tables.virtual_grids()
    unique, links = study.shortlist.schedule(data, grids)
    assert len(unique) == 8791 and len(links) == 2626
    assert Counter(k.mesh for k in unique) == {"S8-H16": 2852, "H16-S16": 2684, "S16-S32": 3255}
    assert sum(len(x) for x in links.values()) == 10834
    for r in req:
        for c in x[r["id"]]:
            cases = links[r["id"], c]
            assert all(cases[k].dt == 0.005 for k in study.tables.CASES)
            assert cases["reverse"].cold
            assert ("half_step" in cases) == (r["slot"] == 0)
            if not r["slot"]:
                assert cases["half_step"].dt == 0.0025


def test_reject_a_sixth_action_or_inconsistent_history(study):
    data = study.panel.read(Path("reports") / study.SEAL)
    spec = data["settings"]["test"]
    for invalid in (["000"] * 5, ["000", "001", "002", "010", "011", "012"]):
        entry = deepcopy(data["requests"][0])
        entry["lists"]["self_play"]["actions"] = invalid
        with pytest.raises(ValueError, match="budget"):
            study.menus(entry, spec)
    r = data["requests"][0]
    r["lists"]["blind"]["best"][-1] = 10.0
    import gzip

    text = gzip.decompress((Path("reports") / study.SHORT).read_bytes()).decode()
    with pytest.raises(ValueError, match="recommendation"):
        study.validate(data["settings"], data["requests"], text)


def test_compare_without_dummy_logits(study):
    data, features = study.recover(Path("reports"))
    ranker = study.screen.Ranker.from_dict(
        study.panel.read(Path("reports/portfolio-choices.json"))["weights"]
    )
    weights = {k: np.zeros(v) for k, v in shapes("screen").items()}
    weights["feature_norm.scale"][:] = 1.0
    weights["base"][:] = ranker.weights
    model = CyclePicker("screen", weights)
    for q in data["requests"][:8]:
        for group in q["lists"].values():
            codes = group["actions"]
            rows = {c: features[q["id"]][c] for c in codes}
            expected = ranker.choose(codes, rows)["learned"]
            decision = model.choose_screen(codes, rows)
            assert decision.code == expected
            assert decision.probabilities == pytest.approx(
                model.choose_screen(codes[::-1], rows).probabilities[::-1]
            )
            with pytest.raises(ValueError, match="five"):
                model.choose_screen(codes, dict(rows, extra={}))


def test_reuse_requires_complete_matching_build(study, tmp_path):
    motions = importlib.import_module("revision_motions")
    cfg = study.panel.read(study.CONFIG)
    r = study.panel.read(Path("reports") / study.SEAL)["requests"][0]
    grids = study.tables.virtual_grids()
    data = dict(settings=cfg, requests=[r])
    jobs, _ = study.shortlist.schedule(data, grids)
    before = list(jobs)[:3]
    raw = study.panel.identify(data, before, {k: "selected" for k in before}, {"sample": "a"})
    root = tmp_path / raw["context"]
    root.mkdir()
    study.panel.source.write_once(root / "requests.json", data)
    study.panel.source.write_once(root / "plan.json", raw)
    for k in before[:-1]:
        (root / (k.token + ".json")).touch()
    with pytest.raises(ValueError, match="complete"):
        motions.sources(jobs, [root], raw["compiled"])
    (root / (before[-1].token + ".json")).touch()
    hits, used = motions.sources(jobs, [root], raw["compiled"])
    assert set(hits) == {k.token for k in before}
    assert used[root.name]["count"] == 3
    with pytest.raises(ValueError, match="complete"):
        motions.sources(jobs, [root], {"sample": "b"})
    different = study.shortlist.identify(data, before, raw["compiled"])
    other = tmp_path / different["context"]
    other.mkdir()
    study.panel.source.write_once(other / "plan.json", different)
    for k in before:
        (other / (k.token + ".json")).touch()
    hits, used = motions.sources(jobs, [root, other], raw["compiled"])
    assert all(len(v) == 2 for v in hits.values())
    assert used[other.name]["count"] == 0
    assert (
        motions.verify_counts(motions.identify(data, jobs, raw["compiled"], used), len(jobs))
        == len(jobs) - 3
    )


def test_end_to_end_without_real_outcomes(study):
    audit = importlib.import_module("revision_results")
    data, features = study.recover(Path("reports"))
    initial = study.panel.read(Path("reports/portfolio-choices.json"))
    linear = study.screen.Ranker.from_dict(initial["weights"])
    weights = {k: np.zeros(v) for k, v in shapes("screen").items()}
    weights["feature_norm.scale"][:] = 1.0
    weights["base"][:] = linear.weights
    model = CyclePicker("screen", weights)
    choices = audit.decision.select(data, features, linear, model)
    assert sum(map(len, choices.values())) == 3648
    _, links = study.shortlist.schedule(data, study.tables.virtual_grids())

    def fake(t):
        scale = int(t.token[:3], 16)
        passed = bool(scale % 3)
        return dict(
            status="completed",
            token=t.token,
            admissible=passed,
            accurate=True,
            failed=[] if passed else ["support"],
            delivery=scale / 4096 if passed else 0.0,
        )

    outcomes = {k: {case: fake(t) for case, t in v.items()} for k, v in links.items()}
    selected = audit.rejoin(data, choices, outcomes)
    assert len(list(audit.grades(data, selected, outcomes))) == 10834
    a = audit.results(data, selected, outcomes)
    assert len(a["summary"]) == 25 and len(a["secondary"]) == 14

    def means(k):
        return np.mean(
            [
                [outcomes[key, v[k]][c]["delivery"] for c in audit.CASES]
                for key, v in selected.items()
            ],
            axis=1,
        )

    for row in (a["primary"], *a["secondary"]):
        delta = means(row["left"]) - means(row["right"])
        assert row["overall"]["difference"] == pytest.approx(delta.mean())
        assert row["overall"]["left"]["attempts"] == 768
        assert len(row["by_mesh"]) == 3
    for key in data["settings"]["test"]["proposals"]:
        assert np.all(means(key + ".duel") <= means(key + ".hindsight") + 1e-12)
    first = data["requests"][0]["id"]
    assert "ranking.hindsight" not in choices[first]
    choices[first]["ranking.duel"] = "invalid"
    with pytest.raises(ValueError, match="budget"):
        audit.rejoin(data, choices, outcomes)
