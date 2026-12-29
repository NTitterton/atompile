"""Angle and load indexing, provenance, stopped trials, state recovery and repeats."""

from types import SimpleNamespace

import pytest

from nanollm.workshop import mesh_trials as t


def grid():
    rows = []
    for _ in range(1024):
        rows.append([["no seat", None, None, None, None, None, None] for _ in range(2)])
    return {name: {"64": rows} for name in t.DRAWINGS}


def test_requests():
    signals = grid()
    signals[t.DRAWINGS[0]]["64"][16][1][0] = "gap"
    with pytest.raises(ValueError):
        list(t.requests(signals))
    signals[t.DRAWINGS[0]]["64"][16][1][0] = "unstable"
    rows = list(t.requests(signals))
    assert len(set(r["key"] for r in rows)) == 1024
    assert rows[18]["rigid"]["reason"] == "unstable"
    assert rows[18]["sign"] == -1 and rows[18]["turn"] == 0.25
    assert rows[-1]["turn"] == 15.9375 and rows[-1]["key"] == "255-m-1"


@pytest.mark.parametrize(
    "args",
    [(0, 1, "0000"), (0, 0, t.DRAWINGS[0]), (True, 1, t.DRAWINGS[0]), (256, -1, t.DRAWINGS[1])],
)
def test_identity(args):
    with pytest.raises(ValueError):
        t.identity(*args)


def test_complete_interrupted_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(t.d.f, "budget", lambda *args: None)
    monkeypatch.setattr(t.pair, "Simulator", SimpleNamespace(local=lambda: None))
    case = next(t.requests(grid()))
    doc = {"cases": [case], "drawings": {case["drawing"]: dict(driver_atoms=2, follower_atoms=3)}}
    root = tmp_path / "trials"
    root.mkdir()
    stamp = dict(plan="fixture")
    t.scan.write_once(root / "setup.json", t.encode(stamp), False)
    for action in t.STAGES:
        assert t.execute((root, action, case, None, 1)) == case["key"]
    rows = t.complete(root, doc, stamp)
    assert t.checked(rows, doc)["states"] == 0
    with pytest.raises(ValueError):
        t.checked(rows + rows, doc)
    with pytest.raises(ValueError):
        t.validate(case, rows[0]["record"], b"")
    extra = root / case["key"] / "state.bin"
    extra.write_bytes(b"")
    with pytest.raises(ValueError, match="Incomplete"):
        t.complete(root, doc, stamp)
    extra.unlink()
    (root / case["key"] / "repeat.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        t.complete(root, doc, stamp)


def test_complete_record(tmp_path, monkeypatch):
    monkeypatch.setattr(t.d.f, "budget", lambda *args: None)
    monkeypatch.setattr(t.pair, "Simulator", SimpleNamespace(local=lambda: None))
    case = next(t.requests(grid()))
    case["rigid"]["reason"] = None
    header = {k: case[k] for k in ("sign", "drawing", "turn", "rigid")}
    raw = b"a" * 240
    row = dict(**header, load_pN_nm=925, stop=None, state=t.hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(t.pair, "measure", lambda *args: (row, raw))
    monkeypatch.setattr(t.pair, "audit", lambda *args: dict(stop=None, sites=5))
    for action in t.STAGES:
        assert t.execute((tmp_path, action, case, None, 1)) == case["key"]
    assert t.final(tmp_path, case, 5)["record"] == row
    with pytest.raises(ValueError):
        t.final(tmp_path, case, 6)
    (tmp_path / case["key"] / "state.bin").write_bytes(raw[::-1] + b"0")
    with pytest.raises(ValueError, match="coordinates"):
        t.read_case(tmp_path, case)


def test_reference_uses_pinned_solver():
    cfg = t.settings()
    record = t.d.read(t.pair.PILOT)
    assert cfg["control"] == t.digest(t.pair.PILOT)
    assert record["source"]["implementation"] == t.digest(t.Path(t.pair.__file__))
    assert record["audit"]["sites"] == 15792
    assert record["row"]["solver"]["solved"]
    assert record["row"]["drawing"] == t.pair.CONTROL
    for j, name in enumerate(t.DRAWINGS):
        mesh = t.pair.gears(name)
        chosen = t.d.read(t.scan.p.PICKS)
        assert name == chosen["motion"]["period-" + str((1, 16)[j])]
        got = chosen["drawings"][name]["drawing"]
        assert t.d.f.signature(mesh.driver) == got["driver"]
        assert t.d.f.signature(mesh.follower) == got["follower"]
