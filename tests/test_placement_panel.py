"""Rebuild the held-out motion comparison from the checked CSV, with no model or CAD."""

import importlib
import json
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def trials(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("placement_trials")


def test_crosscheck_panel(trials):
    d = trials.check(trials.TABLE.read_text())
    p, m = d["policies"], d["models"]
    assert d["requests"] == len({r["id"] for r in d["panel"]}) == 72
    assert len(set(m.values())) == 3
    assert p["validation_winner"] == p["robust_subset"]
    assert m["validation_winner"] == m["robust_subset"] == "robust_subset.617.selected"
    assert m["nominal_all"] == "nominal_all.8029.selected" and m["v1"] == "self_play"
    assert d["evaluated_placements"] == sum(len(set(r["moves"].values())) for r in d["panel"])
    assert d["simulations"] == 919 and d["steps"] == 68962428
    cells = Counter((r["mesh"], r["load"], r["pitch"], r["slot"]) for r in d["panel"])
    assert len(cells) == 72 and {k[3] for k in cells} == {0, 1, 2}
    for name, passed, survived, refined in (
        ("nominal_all", 55, 7, 3),
        ("robust_subset", 72, 9, 4),
        ("v1", 88, 16, 7),
    ):
        arm = p[name]
        assert arm["overall"]["passed"] == passed and arm["entire_panel"] == survived
        assert arm["mesh"]["S16-S32"]["passed"] == 0
        assert arm["mesh"]["S8-H16"]["passed"] == (4 if name == "v1" else 0)
        assert arm["refinement"] == dict(attempts=24, original=refined, refined=refined, changed=0)
    for left, right in d["config"]["contrasts"]:
        key = left + "_vs_" + right
        c = d["comparisons"][key]
        total = c["overall"]
        assert c["same_code"] == sum(r["moves"][left] == r["moves"][right] for r in d["panel"])
        assert (
            total["trials"] == 288 == sum(total[k] for k in ("both", "neither", "gains", "losses"))
        )
        for label, k, side in [(left, "gains", "left"), (right, "losses", "right")]:
            assert total["both"] + total[k] == p[label]["overall"]["passed"]
            assert total[side] == pytest.approx(p[label]["overall"]["unconditional_delivery"])
        for k in ("gains", "losses", "both", "neither"):
            assert total[k] == sum(c["conditions"][tag][k] for tag in d["config"]["cases"])
        assert total["difference"] == pytest.approx(d["contrasts"][key]["delivery"]["difference"])
    primary = d["comparisons"]["robust_subset_vs_nominal_all"]["overall"]
    assert primary["gains"] == 25 and primary["losses"] == 8 and primary["both"] == 47
    assert primary["difference"] > 0 and primary["shared_left"] < primary["shared_right"]


def test_detects_edit_to_selection_or_measurement(trials):
    raw = trials.TABLE.read_text()
    with pytest.raises(ValueError, match="duplicate"):
        trials.check(raw + raw.splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="proposal lock"):
        trials.check(
            raw.replace("delivery,-360,S8-H16,18,11,2,6,220", "reaction,-360,S8-H16,18,11,2,6,220")
        )
    with pytest.raises(ValueError, match="measurements"):
        trials.check(raw.replace(",collision,", ",completed,", 1))
    report = json.loads(trials.REPORT.read_bytes())
    req, data = trials.unpack(raw, report)
    data[0, "041"]["near"]["load_pn_nm"] += 0.01
    with pytest.raises(ValueError, match="operating condition"):
        trials.verify_measurements(req, data, report["config"])
    with pytest.raises(ValueError, match="Changed result"):
        trials.compare({"passed": 1}, {"passed": 2})
