"""Reconstruct trial tables against the earlier 72 requests, without requiring a simulator."""

import importlib
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def studies(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("cycle_trials"), importlib.import_module("cycle_results")


def old_sample(trials):
    """Exercise the new format on actual trials from the previous, nonoverlapping panel."""
    import placement_trials as prior

    plan, values = prior.unpack(prior.TABLE.read_text(), prior.load(prior.REPORT))
    cfg = trials.panel.source.settings()
    cfg["test"]["take"] = 3
    reqs = []
    for r in plan:
        choices = {}
        short = {}
        for _, name in trials.panel.policies(cfg):
            src = (
                "v1"
                if name == "v1"
                else ("nominal_all" if name.startswith("robust_subset") else "robust_subset")
            )
            item = r["selected"][src]
            code = item["move"]
            choices[name] = code
            short[code] = item["short_all_pass"]
        reqs.append(
            dict(
                id=r["id"],
                slot=r["slot"],
                brief=r["brief"],
                choices=choices,
                short=short,
                solvable=True,
            )
        )
    data = dict(requests=reqs, settings=cfg)
    grids = trials.virtual_grids()
    jobs, first, assignments = trials.panel.tasks(
        data, grids, trials.panel.read(trials.panel.source.TRANSFER)
    )
    measured = {}
    for (idx, code), conditions in values.items():
        for case, q in conditions.items():
            k = assignments[plan[idx]["id"], code][case]
            clean = {s: v for s, v in q.items() if s not in ("utility", "accurate", "admissible")}
            assert measured.setdefault(k, clean) == clean
    assert measured.keys() == jobs.keys() and set(first.values()) == {"selected"}
    return data, measured, grids, assignments


def test_recover_historical_counts_and_work(studies, tmp_path):
    trials, results = studies
    data, raw, grids, links = old_sample(trials)
    assert len(raw) == 884 and len(links) == 212
    scores = trials.grade(data, grids, links, raw)
    files = trials.tables(data, raw, scores)
    key = trials.save(tmp_path / trials.READINGS, files[trials.READINGS])
    assert trials.read(tmp_path / trials.READINGS, key) == files[trials.READINGS]
    with pytest.raises(ValueError):
        trials.save(tmp_path / trials.READINGS, "changed")
    req = trials.decode_proposals(files[trials.DECISIONS], {}, data["settings"])
    measured = trials.decode_readings(files[trials.READINGS], raw)
    assert req == data and measured == raw
    new = trials.grade(req, grids, links, measured)
    assert trials.tables(req, measured, new) == files
    d = results.summary(req, measured, new)
    assert d["steps"] == 66311345
    assert d["assigned"] == 919
    assert d["scored"] == 13 * (72 * 4 + 24)
    assert d["profiles"]["v1"]["overall"]["passed"] == 88
    pair = d["labels"]["selected"]
    for x in pair["by_seed"]:
        assert x["left"]["passed"] == 72 and x["right"]["passed"] == 55
        assert x["gained"] == 25 and x["dropped"] == 8 and x["common"] == 47
        assert x["difference"] == pytest.approx(0.0414775744316873)
        assert x["common_left"] == pytest.approx(0.5900458478248967)
        assert x["common_right"] == pytest.approx(0.6173631460645101)
    assert pair["requests"] == dict(better=10, worse=13, equal=49)
    assert pair["percentiles"] == pytest.approx([0.0109922534029394, 0.0706772572225217])
    assert d["league"]["cycle_subset"]["percentiles"] == [0.0, 0.0]
    assert d["labels"]["selected"]["by_mesh"]["S16-S32"]["left"]["passed"] == 0
    with pytest.raises(ValueError, match="reordered"):
        results.groups(dict(req, requests=list(reversed(req["requests"]))))
    power = next(q for q in measured.values() if q["status"] == "completed")
    power["load_work_ev"] += 1
    with pytest.raises(ValueError):
        trials.grade(req, grids, links, measured)


def test_table_corruption(studies):
    trials, _ = studies
    with pytest.raises(ValueError):
        list(trials.rows("dup,dup\n1,2\n"))
    with pytest.raises(ValueError):
        list(trials.rows("a,b\n1,2,3\n"))
    data, raw, _, links = old_sample(trials)
    del raw[next(iter(raw))]
    with pytest.raises(ValueError):
        trials.decode_readings(
            trials.csv_text(trials.encode_readings(raw)),
            {k for d in links.values() for k in d.values()},
        )
    broken = deepcopy(data["requests"][0])
    broken["choices"]["v1"] = "001"
    with pytest.raises(ValueError):
        trials.verify_inputs(dict(data, requests=[broken], excluded=""), {})


def test_replay_full_cycles_and_all_seven_candidates(studies):
    trials, results = studies
    score = importlib.import_module("portfolio_results")
    folder = Path("reports")
    primary = results.panel.read(folder / results.SUMMARY)["results"]
    # The portfolio reader rebuilds all physics outcomes and compares the complete
    # 13-policy report before replaying the seven-candidate study.
    observed, coverage = score.evaluate(folder)
    assert coverage == results.panel.read(folder / score.COVERAGE)
    assert observed == results.panel.read(folder / score.OUTPUT)
    assert primary["measurements"] == sum(primary["status"].values()) == 9793
    assert primary["status"] == {"completed": 4066, "collision": 5714, "unseated": 13}
    assert primary["steps"] == 726423519
    assert primary["proposals"] == 13 * 384
    selected = primary["labels"]["selected"]
    assert selected["overall"]["left"]["passed"] == 1049
    assert selected["overall"]["right"]["passed"] == 1050
    assert selected["percentiles"][0] < 0 < selected["percentiles"][1]
    assert all(x["difference"] > 0 for x in primary["labels"]["sft"]["by_seed"])
    assert primary["profiles"]["v1"]["overall"] == observed["summary"]["v1"]
    assert observed["learned_minus"]["delivered"]["percentiles"][1] < 0
    assert observed["summary"]["ceiling"]["delivery"] == max(
        x["delivery"] for x in observed["summary"].values()
    )
    seven = coverage["pools"]["selected"]["overall"]
    assert seven["long_any"] == 77 > observed["summary"]["ceiling"]["all_passed"] == 76
    assert seven["both_any"] == 57 > seven["same_proposal_both"] == 51
    assert seven["long_without_short_grid"] == 15
    assert seven["selected_league"] == 63
    for pool, n in (("sft", 81), ("selected", 77), ("all", 88)):
        item = coverage["pools"][pool]
        assert item["overall"]["long_any"] == n == item["by_mesh"]["H16-S16"]["long_any"]
        assert item["overall"]["short_grid"] == 93
        for k, v in item["overall"].items():
            assert v == sum(row[k] for row in item["by_mesh"].values())
