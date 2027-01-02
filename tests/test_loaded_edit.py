"""Require the same held positions and sign-specific target moments."""

import pytest

from atompile import loaded_edit as q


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


def test_which_positions_are_required():
    cfg = q.settings()
    assert cfg["proposal"] == q.FIVE
    for name in (q.FIVE, q.SIX, q.UNIFORM):
        panel = list(q.grid(name))
        assert [(v["index"], v["sign"]) for v in panel] == list(q.POSES)
        assert len({v["key"] for v in panel}) == 64
        assert all(v["turn"] == v["index"] / 16 for v in panel)
    with pytest.raises(ValueError):
        list(q.grid(q.old.INDEXED))


def test_coverage_and_paired_comparison():
    controls = {q.SIX: usable(4), q.UNIFORM: usable(1)}
    current = usable(2)
    answer = q.grade(controls, current)
    assert answer["primary"] and not answer["secondary"] and answer["complete"]
    summary = answer["decisions"]["parent"]["overall"]
    assert summary["reference"] == summary["candidate"] == 64
    assert summary["relaxed"]["reference"]["rms_error_pN_nm"] == 4
    assert summary["relaxed"]["change_pN_nm"] == -2
    assert answer["decisions"]["uniform"]["overall"]["relaxed"]["change_pN_nm"] == 1
    fail(current[0, -1])
    fail(controls[q.SIX][8, 1])
    other = q.grade(controls, current)
    assert not other["primary"] and not other["complete"]
    assert other["decisions"]["parent"]["overall"]["matched"] == 62
    assert other["decisions"]["parent"]["overall"]["lost"] == ["000-m"]
    del current[0, -1]
    with pytest.raises(ValueError):
        q.grade(controls, current)


def test_missing_sign_and_extra_neighbor():
    original, candidate = usable(4), usable(2)
    for (_, s), pose in original.items():
        if s < 0:
            fail(pose)
        pose["extra_cc"] = True
    a = q.comparison(original, candidate)
    assert not a["success"]
    assert a["without_extra"]["relaxed"] is None and a["overall"]["matched"] == 32
    assert a["negative"]["gained"] and not a["negative"]["lost"]


def test_geometry_is_bound_to_the_motion_panel():
    cfg = q.settings()
    drive = q.d.read(q.drive.PLAN, cfg["sources"][str(q.drive.PLAN)])
    study = q.d.read(q.old.PLAN, cfg["sources"][str(q.old.PLAN)])
    for w in (q.SIX, q.UNIFORM):
        q.geometry(w, study["drawings"][w], drive["drawings"][w])
        with pytest.raises(ValueError):
            q.geometry(q.FIVE, study["drawings"][w], drive["drawings"][q.FIVE])
