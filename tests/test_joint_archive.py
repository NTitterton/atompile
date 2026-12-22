"""The launch panel must recover every simulation, even a failed seating attempt."""

from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.gears import joint_archive as arc
from nanollm.gears import joint_motion as jm
from nanollm.gears import joint_trials as trial


def test_archive_preserves_unstarted_motion(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import joint_launch as lab

    rows, _ = jm.questions()
    study, cfg = trial.protocol()
    p = lab.Panel(
        "train",
        rows,
        [{"codes": ["220"] * 15}],
        [0],
        0.005,
        {0: trial.cases(rows[0], study, cfg)},
        [(0, 1, "220")],
        {},
    )

    def blocked(*_):
        return dict(
            status="unseated",
            reason="Unresolved initial load",
            admissible=False,
            accurate=False,
            utility=-1.0,
            steps=0,
            failed=["unseated"],
            credit=0.0,
        )

    monkeypatch.setattr(trial, "simulate", blocked)
    key = p.jobs[0]
    record = p.measure(key)
    p.check(key, record)
    table = arc.table(p, {key: record})
    file = tmp_path / "measurements.parquet"
    pq.write_table(table, file)
    recovered = arc.restore(p, pq.read_table(file))
    assert recovered == {key: record}
    first = table.to_pylist()[0]
    assert first["mesh"] == trial.geometry(1).key != "S8-H16"
    assert first["first_stage"] and first["driver_cut"] == 0 and first["follower_cut"] == 59
    assert first["span_angstrom"] > 70 and first["initial_phase_teeth"] is None
    with pytest.raises(ValueError, match="No seated"):
        arc.pose(None, first)
    for k, v in (
        ("case", "near"),
        ("program", 2),
        ("span_angstrom", 90.0),
        ("elapsed_ps", 5.0),
        ("reason", None),
        ("credit", 0.9),
        ("first_stage", False),
    ):
        rows = table.to_pylist()
        rows[0][k] = v
        with pytest.raises(ValueError):
            arc.restore(p, pa.Table.from_pylist(rows, schema=arc.SCHEMA))
    bad = deepcopy(record)
    bad["results"]["nominal"]["unexpected"] = 5.0
    with pytest.raises(ValueError, match="fields"):
        arc.table(p, {key: bad})
