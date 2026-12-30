"""Local patch coverage and fixed repair inventory."""

import json
from pathlib import Path

import pytest

from atompile import repair_sequences as g


def test_eligible():
    plan = json.loads(Path("configs/repair-sequences.json").read_bytes())
    baseline = Path("reports/steady-patch.json")
    if not baseline.exists():
        pytest.skip("No independent controls")
    known = json.loads(baseline.read_bytes())
    g.validate(plan, known)
    for change in ({"gears": {}}, {"masses_mDa": 0}):
        with pytest.raises(ValueError):
            g.validate({**plan, **change}, known)
    with pytest.raises(ValueError):
        g.validate(plan, {**known, "steady": [19]})


def test_unresolved():
    trial = dict(
        zero=dict(record=None),
        steps=[dict(level="high", axis="04-", pulse=dict(record=None, release=None))],
    )
    row = g.shapes(trial, {}, (None, None))
    assert row["loaded"] == row["unloaded"] == 0
    assert set(row["points"]) == {"start", "on-1", "off-1"}
    assert list(g.points(trial))[1][1] == "cycle-01/-1265.bin"
    with pytest.raises(ValueError):
        g.shapes(trial, {"off-1": None}, (None, None))
