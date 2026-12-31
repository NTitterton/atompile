"""Check controls and release tables against the original controller replay."""

import json
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pytest
from test_startup_readings import launch
from test_torque import pair
from test_torque_rise_run import native

from nanollm.workshop import reading_archive as data

a = data.api


def test_source_inventory():
    assert len(data.sources()) == 14
    assert len(data.MODULES) == len(set(data.MODULES))
    assert len({q.__name__ for q in data.MODULES}) == len(data.MODULES)
    for k, f in data.sources().items():
        if k == "sparse-feedback.json" and not f.exists():
            continue
        assert f.is_file()
    assert data.COMMON["steps"] == pa.int32()
    for field in a.READINGS:
        assert data.TRACE.field(field).type == pa.list_(pa.float64())
    with pytest.raises(ValueError):
        data.table([dict(start=0, step=0.5)], data.START)


@native
@pytest.mark.parametrize("profile", ["live", "every12", "driver12", "clock12", "delayed12"])
def test_native_command_roundtrip(profile):
    src = launch()
    setup = a.start(0, a.PRACTICE[0], src, src["initial_phase_teeth"])
    signal = [1.5] * 168
    runner = data.controller.fast if profile == "live" else data.controller
    x, q = runner.drive(pair(), src, profile, signal)
    original = data.controller.fast.record(x, q, "frozen", src)
    result, trace, score = a.pack(4, setup, profile, original, signal)
    record = data.table([result], data.VERDICT).to_pylist()[0]
    stored = data.table([trace], data.TRACE).to_pylist()[0]
    assert a.recover(4, setup, record, stored, signal) == (original, score)
    assert record["status"] == "slipped" and not record["ok"]
    assert stored["steps"] == len(x) - 1
    changed = deepcopy(stored)
    changed["forward_rad"][1] += 0.15
    with pytest.raises(ValueError):
        a.recover(4, setup, record, changed, signal)
    with pytest.raises(ValueError):
        a.recover(4, setup, dict(record, decisions=300), stored, signal)
    with pytest.raises(ValueError):
        a.recover(4, setup, dict(record, metrics_json='{"travel":[]}'), stored, signal)


def test_release_when_available():
    if not data.RECEIPT.exists():
        pytest.skip("Awaiting the second traversal and table archive")
    receipt = json.loads(data.RECEIPT.read_bytes())
    proof = json.loads(data.PROOF.read_bytes())
    assert proof["dataset"] == receipt["sha256"]
    assert {k: receipt[k] for k in data.details()} == data.details()
    assert proof["counts"] == receipt["counts"] == a.sizes()
    assert proof["atoms"] == sum(x for x, _ in a.SHAPES.values())
    for part, count in a.sizes()["launches"].items():
        assert proof["measured"][part]["launches"] == count
    summary = json.loads(Path("reports/sparse-feedback.json").read_bytes())
    assert proof["keep"] == {k: v["complete_intervals_ps"] for k, v in summary["grades"].items()}
    if not data.FOLDER.exists():
        return
    db = a.evidence(data.FOLDER, sha256=receipt["sha256"])
    assert {k: proof[k] for k in ("keep", "atoms", "measured")} == a.replay(db)
