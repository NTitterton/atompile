"""The two bodies can have overlapping nominations. Count each distinct child once."""

from copy import deepcopy

import pytest

from scripts.workshop import trim_transfer as c


def fake(inventory=None):
    result = {}
    for tag in c.task.PARENTS:
        moves = dict(zip(c.task.METHODS, (0, 0, 1, 1, 0), strict=True))
        drawings = {
            k: inventory["cases"][tag]["children"][i]["carbon_sha256"]
            if inventory
            else f"{tag}.{i}"
            for k, i in moves.items()
        }
        result[tag] = dict(moves=moves, drawings=drawings, unique=[0, 1])
    return result


def row(mass, n):
    directions = {
        c.static.a.key(a, s): dict(returns=True, passed=i < n)
        for i, (a, s) in enumerate(c.static.a.AXES)
    }
    return dict(
        directions=directions,
        mass_mDa=mass,
        nominal_pN_nm=1070,
        passed=n == 8,
        successes=n,
        returned=8,
        margin_mdeg=0.1,
        valid=8,
    )


def test_count():
    q = fake()
    roster = c.score.resolve(q)
    assert len(roster) == 4
    parents = {
        tag: row(mass, 6 + 2 * i)
        for i, (tag, mass) in enumerate(zip(c.task.PARENTS, c.task.MASSES, strict=True))
    }
    children = {k: row(parents[p]["mass_mDa"], 8 - i) for k, (p, i, _) in roster.items()}
    kids = list(children)
    result = c.score.grade(q, parents, children)
    assert result["passed"] == 2 and result["repaired"] == 1
    assert all(
        not d["same_as_estimate"] and d["vs_estimate"]["delta"] == 1
        for d in result["drawings"].values()
    )
    children[kids[0]]["mass_mDa"] += 1
    with pytest.raises(ValueError, match="mass|body"):
        c.score.grade(q, parents, children)
    del children[kids[0]]
    with pytest.raises(ValueError, match="Missing"):
        c.score.grade(q, parents, children)
    q["both-39"]["drawings"]["guided-direct"] = "other"
    with pytest.raises(ValueError, match="identities"):
        c.score.resolve(q)


def test_panel():
    if not c.t.PLAN.is_file():
        pytest.skip("Need transfer inventories")
    pin = c.digest(c.t.PLAN)
    inventory, _ = c.t.frozen(pin)
    inputs = c.plan.locked(c.PLAN)
    choices = fake(inventory)
    info = c.geometry(inputs, inventory, choices).record
    assert len(info["profiles"]) == 4
    parents = {key: row(m, 5) for key, m in zip(c.task.PARENTS, c.task.MASSES, strict=True)}
    data = {
        k: dict(
            plan=pin,
            name=k,
            level=c.LEVEL,
            magnitude=1070,
            zero=c.op.early.stopped("No equilibrium"),
            loads={
                c.static.a.key(a, s): dict(**c.op.early.stopped("No common zero"), release=None)
                for a, s in c.static.a.AXES
            },
        )
        for k in info["profiles"]
    }
    result, decision = c.evaluate(info, data, pin, parents)
    assert decision["passed"] == decision["repaired"] == 0
    assert all(r["successes"] == r["valid"] == r["returned"] == 0 for r in result.values())
    altered = deepcopy(data)
    altered[next(iter(data))]["name"] = "wrong"
    with pytest.raises(ValueError, match="assignment"):
        c.evaluate(info, altered, pin, parents)


def test_repeat(tmp_path, monkeypatch):
    info = {"profiles": {k: dict(follower_atoms=1) for k in c.score.resolve(fake())}}
    pin = "7" * 64
    folder = tmp_path / c.LEVEL
    folder.mkdir()
    with pytest.raises(ValueError, match="traversal"):
        c.collect(tmp_path, info, pin)
    (folder / "plan.sha256").write_bytes(pin.encode())
    for run in ("first", "second"):
        for name in info["profiles"]:
            (folder / run / name).mkdir(parents=True)
    monkeypatch.setattr(c.static, "read", lambda path, *args: dict(phase=path.parent.name))
    with pytest.raises(ValueError, match="repeat"):
        c.collect(tmp_path, info, pin)


def test_repeat_public():
    if not c.OUT.is_file():
        pytest.skip("Awaiting the measured panel")
    summary = c.t.read(c.OUT)
    pin = summary["picks"]
    out = c.pack("check", None, None, c.prepare(pin).record, pin, summary["parent_report"])
    assert 2 <= out["decision"]["distinct"] <= 10 and out == summary
