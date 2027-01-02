"""Check frozen placement, record order, resumption and the archived torque controls."""

from __future__ import annotations

import hashlib
import inspect
from copy import deepcopy
from functools import lru_cache

import pytest

from nanollm.workshop import flexible_finals as f

q, t = f.q, f.t
W = "11" + "0" * 14
ROLES = dict(learned=W, search=W, league=None, local=None)


@lru_cache(maxsize=1)
def historical():
    return f.inputs()


def experiment():
    drawings, reference = historical()
    rigid = {k: r["record"]["rigid"] for k, r in reference.items()}
    missing = dict.fromkeys(f.scan.FIELDS)
    missing["reason"] = "no seat"
    f.scan.checked(list(missing.values()))
    rigid.update({(W, i, s): missing for i, s in q.POSES})
    cases = f.cases(ROLES, rigid, reference)
    new = []
    for c in cases:
        if c["source_key"] is None:
            row, raw = f.forces.measure(None, None, W, c["turn"], c["sign"], c["rigid"])
            check = f.forces.audit(None, None, row, raw)
            new.append(dict(key=c["key"], record=row, check=check))
    names = {**drawings, W: drawings[q.UNIFORM]}
    return dict(roles=ROLES, drawings=names, cases=cases), new, reference


def test_solver_equivalence():
    assert inspect.getsource(f.forces.measure) == inspect.getsource(f.pair.measure)
    assert inspect.getsource(f.forces.audit) == inspect.getsource(f.pair.audit)
    for key in (
        "VERSION",
        "FAILURES",
        "encode",
        "solve",
        "scan",
        "check",
        "energy_derivatives",
        "pieces",
    ):
        assert getattr(f.forces, key) is getattr(f.pair, key)
    with pytest.raises(ValueError):
        f.forces.placed(f.pair.CONTROL, 0.0, 0.15)


def test_register_calibration():
    names, old = historical()
    assert all(info["pair_mDa"] == 115570736 for info in names.values())
    assert f.geometry(q.UNIFORM)[1] == names[q.UNIFORM]
    assert f.geometry(q.INDEXED)[1] == names[q.INDEXED]
    starts = {k: r["record"]["rigid"] for k, r in old.items()}
    roles = dict(ROLES, learned=q.UNIFORM, search=q.INDEXED)
    assert len(f.cases(roles, starts, old)) == 128
    with pytest.raises(ValueError):
        f.cases(roles, dict(starts, bad=1), old)
    with pytest.raises(ValueError):
        f.cases(roles, starts, {})
    starts[q.UNIFORM, 0, 1] = starts[q.UNIFORM, 0, -1]
    with pytest.raises(ValueError):
        f.cases(roles, starts, old)


def test_replay_with_unavailable_seats():
    doc, new, ref = experiment()
    report = f.report(doc, "f" * 64, new, ref, q.d.stamp(new))
    assert report["measured"]["states"] == report["audited"] == report["rechecked"] == 0
    assert report["requests"] == 192 and report["new"] == 64 and report["reused"] == 128
    r = report["results"]
    assert not r["success"] and r["coverage"][W]["status"] == {"no seat": 64}
    assert r["common"]["matched"] == 0
    assert r["matched"][q.INDEXED]["overall"]["matched"] > 0
    assert report["max_difference_pN_nm"] is None
    for bad in (new[:63], new + new[:1], new[::-1]):
        with pytest.raises(ValueError):
            f.report(doc, "f" * 64, bad, ref, None)


@pytest.mark.parametrize(
    "field,value",
    [
        ("sign", True),
        ("load_pN_nm", 0),
        ("drawing", q.INDEXED),
        ("turn", 0.01),
        ("state", "0" * 64),
        ("rigid", {}),
        ("stop", None),
    ],
)
def test_no_pose_substitution(field, value):
    doc, new, ref = experiment()
    new[0]["record"][field] = value
    with pytest.raises(ValueError):
        list(q.join(doc, new, ref))


def test_trial_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(f.pair.Simulator, "local", lambda: None)
    monkeypatch.setattr(f.d.f, "budget", lambda *a: None)
    doc, new, _ = experiment()
    c = doc["cases"][-64]

    def run(stage):
        return f.execute((tmp_path, stage, c, None, 1))

    with pytest.raises(ValueError):
        run("repeat")
    for stage in ("measure", "measure", "repeat", "audit", "recheck"):
        assert run(stage) == c["key"]
    assert t.final(tmp_path, c, q.SITES) == new[0]
    (tmp_path / c["key"] / "extra.json").write_text("test")
    with pytest.raises(ValueError):
        t.final(tmp_path, c, q.SITES)
    with pytest.raises(ValueError):
        f.execute((tmp_path, "measure", doc["cases"][0], None, 1))


def test_changed_endpoint_or_audit_cannot_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(f.pair.Simulator, "local", lambda: None)
    monkeypatch.setattr(f.d.f, "budget", lambda *a: None)
    doc, _, ref = experiment()
    c = doc["cases"][-64]
    row = deepcopy(ref[q.UNIFORM, 0, 1]["record"])
    row["drawing"] = c["drawing"]
    c["rigid"] = row["rigid"]
    raw = b"x" * (48 * q.SITES)
    row["state"] = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(f.forces, "measure", lambda *a: (row, raw))
    proof = dict(sites=q.SITES, stop=None)
    monkeypatch.setattr(f.forces, "audit", lambda *a: proof)

    def run(stage):
        return f.execute((tmp_path, stage, c, None, 1))

    run("measure")
    row["energy_eV"] += 1
    with pytest.raises(ValueError):
        run("repeat")
    row["energy_eV"] -= 1
    run("repeat")
    run("audit")
    proof["sites"] -= 1
    with pytest.raises(ValueError):
        run("recheck")
    proof["sites"] += 1
    run("recheck")
    (tmp_path / c["key"] / "state.bin").write_bytes(b"a" + raw[1:])
    with pytest.raises(ValueError):
        t.final(tmp_path, c, q.SITES)


def test_committed_measurements():
    if not q.REPORT.exists():
        pytest.skip("Awaiting signed poses")
    pin = f.digest(q.PLAN)
    doc, ref = f.locked(pin)
    tape = t.read(q.RAW)
    expected = f.report(doc, pin, tape, ref, f.digest(q.RAW))
    assert f.encode(expected) == q.REPORT.read_bytes()
    assert expected["requests"] == 64 * len(doc["drawings"])
    assert expected["new"] == expected["replayed"]


def test_collection_and_public_check(tmp_path, monkeypatch):
    from types import SimpleNamespace

    doc, new, ref = experiment()
    doc.update(two="a" * 64, eight="b" * 64)
    monkeypatch.setattr(q, "REPORT", tmp_path / "out.json")
    monkeypatch.setattr(q, "RAW", tmp_path / "out.json.gz")
    monkeypatch.setattr(f, "locked", lambda *a: (doc, ref))
    monkeypatch.setattr(f, "plan", lambda *a, **kw: doc)
    monkeypatch.setattr(f.d.f, "budget", lambda *a: None)

    def recovered(root, subset, stamp):
        assert len(subset["cases"]) == len(new)
        assert [c["key"] for c in subset["cases"]] == [v["key"] for v in new]
        assert stamp == f.setup("1" * 64)
        return new

    monkeypatch.setattr(t, "complete", recovered)
    args = SimpleNamespace(
        stage="pack", plan="1" * 64, library=None, root=tmp_path, output_reserve_gb=1
    )
    result = f.collect(args)
    assert result["endpoints"] > 0 and result["new"] == 64
    with pytest.raises(ValueError):
        f.collect(args)
    for phase in ("verify", "check"):
        args.stage = phase
        assert f.collect(args) == result
    q.REPORT.write_bytes(q.REPORT.read_bytes() + b" ")
    with pytest.raises(ValueError):
        f.collect(args)
