"""Coverage and torque changes must refer to the same signed poses."""

import math
from collections import Counter
from copy import deepcopy

import pytest

from atompile import flexible_finals as q

W = "1" + "0" * 15
ROLES = dict(learned=W, search=W, league=None, local=q.INDEXED)


def usable(error):
    return {
        (i, s): dict(
            status="usable",
            reasons=[],
            rigid=462.5 * s + 2 * error,
            flex=462.5 * s + error,
            extra_cc=False,
        )
        for i, s in q.POSES
    }


def fail(row):
    row.update(status="unresolved", reasons=["angle bound"], flex=None)


def test_sampling_and_phases():
    cfg = q.settings()
    assert len(q.POSES) == 64 and len(set(q.POSES)) == 64
    assert len(set(cfg["indices"])) == 32
    for axis in (lambda i: i // 16, lambda i: i % 16):
        assert Counter(map(axis, q.PHASES)) == {i: 2 for i in range(16)}
    assert q.code(0, 1) == "000-p" and q.code(251, -1) == "251-m"
    assert len({c["key"] for c in q.grid(ROLES)}) == 192


@pytest.mark.parametrize("i,s", [(0, 0), (256, 1), (0, True), (1, -1), (0, 1.0), (0.0, 1)])
def test_bad_pose(i, s):
    with pytest.raises(ValueError):
        q.code(i, s)


def test_distinct_orientations_and_optional_roles():
    assert q.drawings(ROLES) == (*q.REFERENCES, W)
    v = W[::-1]
    assert q.drawings(dict(ROLES, league=v)) == (*q.REFERENCES, v, W)
    two = {"learned": W, "search": W}
    eight = dict(local={"wheel": q.INDEXED}, league=None)
    assert q.nominations(two, eight) == ROLES
    assert q.drawings(dict(ROLES, learned=q.UNIFORM, search=q.UNIFORM)) == q.REFERENCES
    with pytest.raises(ValueError):
        q.nominations(two, dict(eight, oracle=None))
    with pytest.raises(ValueError):
        q.nominations(dict(two, search=None), eight)


@pytest.mark.parametrize("bad", [None, "0" * 17, "4" * 16, "../", "０" * 16, 16, False])
def test_bad_drawing(bad):
    with pytest.raises(ValueError):
        q.drawings(dict(ROLES, learned=bad))
    with pytest.raises(ValueError):
        q.wheel(bad)


def test_nominal_and_matched_rms():
    rows = {q.UNIFORM: usable(8), q.INDEXED: usable(0), W: usable(3)}
    answer = q.grade(ROLES, rows)
    assert answer["complete"] and answer["success"]
    assert answer["common"]["matched"] == 64
    pair = answer["matched"][W]
    for level in ("overall", "negative", "positive", "without_extra"):
        r = pair[level]
        assert r["relaxed"]["change_pN_nm"] == -5 and r["rigid"]["change_pN_nm"] == -10
        assert r["relaxed"]["closer"] == len(r["kept"])
        assert r["relaxed"]["candidate"]["rms_error_pN_nm"] == 3
    rows[W][0, -1]["flex"] -= 8
    result = q.contrast(rows[q.UNIFORM], rows[W], -1)
    assert result["relaxed"]["candidate"]["rms_error_pN_nm"] == math.sqrt((31 * 9 + 25) / 32)
    assert not q.decision(q.comparison(usable(3), usable(3)))
    assert q.contrast(usable(0), usable(2))["relaxed"]["change_percent"] is None
    with pytest.raises(ValueError):
        q.contrast(usable(0), usable(1), 0)


def test_cannot_trade_a_loss_for_more_usable_positions():
    a, b = usable(100), usable(1)
    fail(a[0, 1])
    fail(a[0, -1])
    retained = q.comparison(a, b)
    assert q.decision(retained) and not retained["overall"]["complete"]
    fail(b[8, -1])
    c = q.comparison(a, b)
    assert c["overall"]["lost"] == ["008-m"]
    assert c["overall"]["gained"] == ["000-p", "000-m"]
    assert c["overall"]["relaxed"]["change_pN_nm"] == -99
    assert not q.decision(c)
    assert q.coverage(a)["reasons"] == {"angle bound": 2}


def test_both_signs_required():
    a, b = usable(8), usable(4)
    for k in q.POSES:
        if k[1] == 1:
            fail(a[k])
    result = q.comparison(a, b)
    assert result["overall"]["relaxed"]["change_pN_nm"] < 0
    assert not result["overall"]["lost"] and not q.decision(result)
    for r in a.values():
        fail(r)
    assert q.contrast(a, b)["rigid"] is None
    assert q.common(dict(a=a, b=b))["torques"]["a"]["rigid"] is None
    assert not q.decision(q.comparison(a, b))


def test_no_silent_subset_changes():
    a, b, c = usable(8), usable(3), usable(4)
    fail(c[251, 1])
    for k in q.POSES:
        if k[1] == 1:
            a[k]["extra_cc"] = True
        else:
            b[k]["extra_cc"] = True
    rows = {q.UNIFORM: a, W: b, q.INDEXED: c}
    g = q.grade(ROLES, rows)
    assert g["matched"][W]["without_extra"]["matched"] == 0
    assert g["matched"][W]["overall"]["matched"] == 64
    assert g["common"]["matched"] == 63 and "251-p" not in g["common"]["kept"]
    assert g["success"]
    with pytest.raises(ValueError):
        q.grade(ROLES, {W: b})
    del a[0, 1]
    with pytest.raises(ValueError):
        q.grade(ROLES, rows)


def test_old_records_and_unsolved_controls():
    _, controls = q.historical(q.settings())
    assert len(controls) == 128
    assert all(len(r["record"]["drawing"]) == 16 for r in controls.values())
    roles = dict(ROLES, search=q.UNIFORM, learned=q.UNIFORM)
    req = [
        dict(
            c,
            rigid=controls[c["drawing"], c["index"], c["sign"]]["record"]["rigid"],
            source_key=controls[c["drawing"], c["index"], c["sign"]]["key"],
        )
        for c in q.grid(roles)
    ]
    doc = dict(cases=req, roles=roles)
    assert len(list(q.join(doc, [], controls))) == 128
    for bad in (False, None, {}, req[0]):
        with pytest.raises(ValueError):
            list(q.join(doc, [bad], controls))
    changed = deepcopy(controls)
    changed[q.UNIFORM, 0, 1]["record"]["load_pN_nm"] *= -1
    with pytest.raises(ValueError):
        list(q.join(doc, [], changed))
    with pytest.raises(ValueError):
        list(q.join(doc, [], {}))
    req[0]["index"] = False
    with pytest.raises(ValueError):
        list(q.join(doc, [], controls))
