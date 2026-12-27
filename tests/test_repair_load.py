"""Pair the actual deployments, retaining both load signs and duplicated choices."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from atompile.fetch import digest
from nanollm.rival import game, loading, repair
from nanollm.rival import repair_load as h


def cohorts(count):
    choices = []
    controls = []
    starts = game.openings()
    for i in range(count):
        before = starts[i % len(starts)].program
        after = starts[(i + 1) % len(starts)].program
        choices.append(dict(opening=before, base=before, sft=before, league=after))
        controls.append(dict(opening=before, rule=after, readings=before))
    return choices, controls


def test_signs_share_transfer_case():
    main, other = cohorts(18)
    study = h.schedule(main, other)
    assert len(study["jobs"]) == 72
    for i, ids in enumerate(study["calls"]):
        expected = replace(repair.assignment(i)[2], pitch=0.0, diameter=0.0)
        assert ids["opening"] == ids["sft"] == ids["base"] == ids["readings"]
        assert ids["league"] == ids["rule"] and ids["league"] != ids["opening"]
        for key in h.settings()["players"]:
            for sign, index in zip((1, -1), ids[key], strict=True):
                job = study["jobs"][index]
                assert f"{i:03}/{key}" in job["labels"]
                build = main[i].get(key) or other[i][key]
                assert loading.arguments(study, job) == (game.Build(*build), expected, sign, 10)


def test_no_silent_replacements():
    main, other = cohorts(18)
    with pytest.raises(ValueError, match="Incomplete"):
        h.schedule(main, other[:-1])
    other[2]["opening"] = other[3]["opening"]
    with pytest.raises(ValueError, match="opening"):
        h.schedule(main, other)


def test_paired_count():
    assert h.pairs([1, 0, 0, 1, 1], [1, 0, 1, 0, 0]) == dict(
        both=1, neither=1, first_only=2, second_only=1
    )
    with pytest.raises(ValueError):
        h.pairs([1], [])


def test_primary_uses_both_signs():
    study = h.schedule(*cohorts(18))
    fail = dict(status="unseated", accepted=False, failed=["unseated"])
    ok = json.loads(Path("reports/static-load-pilot.json").read_bytes())["receipt"]["result"]
    assert ok["accepted"]
    records = [fail] * len(study["jobs"])
    for i in study["calls"][0]["league"]:
        records[i] = ok
    records[study["calls"][1]["sft"][0]] = ok
    totals = h.describe(study, records)
    assert totals["physical"]["accepted"] == 3
    assert totals["counts"]["league"]["both"] == 1
    assert totals["counts"]["sft"]["both"] == 0
    assert totals["counts"]["opening"]["positions"] == 36
    assert totals["primary"]["paired_sessions"] == dict(
        both=0, first_only=1, second_only=0, neither=17
    )
    assert totals["other"]["rule"]["same_build"] == 18
    study["jobs"][0]["sign"] = -1
    with pytest.raises(ValueError, match="signed"):
        h.describe(study, records)


def test_prepared_plan_verifies_both_deployments(monkeypatch, tmp_path):
    pytest.importorskip("safetensors")
    pytest.importorskip("torch")
    from nanollm.workshop import assess, study

    main, other = cohorts(repair.size())
    a, b = tmp_path / "model.json", tmp_path / "controls.json"
    monkeypatch.setattr(assess, "SEAL", a)
    monkeypatch.setattr(h, "CONTROLS", b)
    a.write_text(
        json.dumps(
            dict(
                protocol=study.PIN,
                source=digest(Path(assess.__file__)),
                models=dict(base=study.settings()["revision"]),
                builds=main[: assess.cfg()["sessions"]],
            )
        )
    )
    for q in other:
        q.update(blind=q["rule"], supervised=q["rule"], local=q["rule"])
    b.write_text(
        json.dumps(
            dict(
                plan=repair.PIN,
                policy=digest(repair.SOURCE),
                language=digest(Path(h.repair_results.language.__file__)),
                builds=other,
            )
        )
    )
    assert h.plan(digest(a), digest(b))["study"] == h.schedule(main, other)
    with pytest.raises(ValueError):
        h.plan("0" * 64, digest(b))
    with pytest.raises(ValueError):
        h.plan(digest(a), "0" * 64)
