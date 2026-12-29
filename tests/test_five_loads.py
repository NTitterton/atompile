"""The lineup and all requests are public before the first additional launch."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from atompile.fetch import digest
from nanollm.workshop import five_loads as f

PIN = "e0e188b217c456f534359af284c4f7939e6f73307d3a6f669fb3ba3eb56ade42"


def test_plan():
    assert digest(f.DRAWINGS) == PIN
    planned = json.loads(f.DRAWINGS.read_bytes())
    actual = f.plan()
    assert actual.keys() == planned.keys()
    # Rebuilding a moment or a radius can round differently on another CPU.
    for name in actual["drawings"]:
        first, second = actual["drawings"][name], planned["drawings"][name]
        for k in ("moment_Da_A2", "envelope_A", "diameters_A"):
            assert first.pop(k) == pytest.approx(second.pop(k), rel=1e-12)
    assert actual == planned
    ref = actual["drawings"]["reference"]
    assert ref["mass_mDa"] == 136335168 and ref["budgets"] == [100]
    assert not actual["drawings"]["intact"]["within_envelope"]
    assert sum(x["budgets"] == [90, 100] for x in actual["drawings"].values()) == 10
    with pytest.raises(ValueError, match="plan"):
        f.seal("0" * 64)


def test_preserve_measurements(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import body_drives as b

    assert f.settings()["previous"] == list(b.CASES)
    old = list(b.trials())
    assert [(j, *q) for j in range(8) for q in f.cases(2, j)] == old
    for name, pair in b.recover().items():
        rig = f.fleet()[name]
        assert rig.vector == pair.vector
        for which in ("driver", "follower"):
            assert f.signature(getattr(rig.machine, which)) == f.signature(
                getattr(pair.machine, which)
            )
    for panel in b.PANELS:
        assert f.mode(panel) == dict(pitches=16, dt=b.PANELS[panel])
        all_keys = list(f.jobs(panel, True))
        wanted = set(f.jobs(panel))
        assert len(all_keys) == len(set(all_keys)) == 480
        assert len(wanted) == 456
        assert [k for k in all_keys if f.prior(k)] == [k for k in all_keys if k not in wanted]
        assert len({f.filename(k) for k in all_keys}) == 480
        replay = [
            (k, trial)
            for k in all_keys
            for drive, start, trial in f.cases(*k[2:])
            if (drive, k[3], start) in f.REPLAY
        ]
        assert len(replay) == 120
    with pytest.raises(ValueError, match="Reuse"):
        f.visit(Path("not-needed"), ("5fs", "selected", 2, 1), {}, 1, False)


@pytest.mark.parametrize(
    "index,tooth", [(1.0, 2), (-1, 1), (4, -1), (5, 0), (0, 8), (False, 3), (1, True)]
)
def test_bad_group(index, tooth):
    with pytest.raises(ValueError):
        list(f.cases(index, tooth))
    with pytest.raises(ValueError):
        f.filename(("5fs", "ring", index, tooth))


def test_trials():
    for i, load in enumerate((650, 787.5, 925, 1062.5, 1200)):
        for tooth in range(8):
            cases = list(f.cases(i, tooth))
            assert len(cases) == len({s[:2] for s in cases}) == 8
            for drive, label, case in cases:
                assert case["cold"] == label.startswith("cold")
                assert case["start"] == tooth
                assert case["load_pn_nm"] == (-load if label.endswith("reverse") else load)
                assert case["scale"] == 1 and case["pitch_ps"] == 42
                assert case["axial_delta"] == case["span_delta"] == 0
                assert drive in ("torque", "speed")
    with pytest.raises(ValueError, match="Unknown"):
        list(f.jobs("other"))


def test_groups_without_a_simulator(monkeypatch, tmp_path):
    key = ("5fs", "reference", 0, 0)
    proof = dict(plan=PIN, kernels={"speed": "x"})
    (tmp_path / "5fs").mkdir()
    monkeypatch.setattr(f.rows, "check", lambda *_: None)
    monkeypatch.setattr(f.rows, "launch", lambda *_: dict(steps=42))
    monkeypatch.setattr(f.shutil, "disk_usage", lambda _: SimpleNamespace(free=2_000_000_000))
    with pytest.raises(ValueError, match="reserve"):
        f.visit(tmp_path, key, proof, 2, False)
    assert f.visit(tmp_path, key, proof, 1, False) == 336
    path = tmp_path / f.filename(key)
    previous = path.read_bytes()
    monkeypatch.setattr(f.rows, "launch", lambda *_: pytest.fail("repeated"))
    for inspect in (False, True):
        assert f.visit(tmp_path, key, proof, 1, inspect) == 336
    assert path.read_bytes() == previous
    valid = f.check_file(path, key, proof)
    with pytest.raises(ValueError, match="receipt"):
        f.check_file(path, key, {**proof, "plan": "bad"})
    with pytest.raises(ValueError, match="receipt"):
        f.check_file(path, ("5fs", "reference", 0, 1), proof)
    with pytest.raises(ValueError, match="eight"):
        f.group(key, valid[:-1])
    with pytest.raises(ValueError, match="assignment"):
        f.group(key, valid[::-1])
    path.write_bytes(gzip.compress(b"x" * (f.LIMIT + 1)))
    with pytest.raises(ValueError, match="Oversized"):
        f.check_file(path, key, proof)
    other = tmp_path / "other"
    other.symlink_to(path)
    with pytest.raises(ValueError, match="link"):
        f.check_file(other, key, proof)
