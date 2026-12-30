"""Evaluate compact selection, separate tests and launch replay."""

from itertools import product

import pytest

from atompile import compact_drive as t
from nanollm.workshop import compact_drive as m


def nominees():
    p = m.b.checked(m.b.PLAN, m.NOMINATIONS)
    return p, m.b.settings()


def test_geometry_only():
    plan, cfg = nominees()
    chosen = t.choose(plan, cfg)
    assert chosen["eligible"] == 36 and chosen["novel"] == 17
    assert [x[:12] for x in chosen["selected"].values()] == [
        "db3ca0acfb4f",
        "a476211db4e8",
        "ff45e0041ff9",
    ]
    assert [plan["finalists"][chosen["selected"][x]]["mass_mDa"] for x in t.NAMES] == [
        112304655,
        112412754,
        112474825,
    ]
    reverse = dict(plan, finalists=dict(reversed(list(plan["finalists"].items()))))
    assert t.choose(reverse, cfg) == chosen
    row = plan["finalists"][chosen["selected"]["light"]]
    row["shaft_A"] = 0.051
    with pytest.raises(ValueError, match="geometry"):
        t.choose(plan, cfg)


def test_schedule_and_names():
    groups = list(m.groups())
    assert len(groups) == len({m.label(g) for g in groups}) == 96
    assert {g[2] for g in groups} == set(t.MOUNTS)
    for bad in (
        (),
        ("rough", "CD", "fixed", 1),
        (*groups[0][:3], False),
        (groups[0][0], "../../outside", "fixed", 0),
    ):
        with pytest.raises(ValueError):
            m.label(bad)


def synthetic():
    base, cfg = nominees()
    selection = t.choose(base, cfg)["selected"]
    drawings = {k: dict(base["finalists"][x], carbon_sha256=x) for k, x in selection.items()}
    response = {
        u: dict(
            status=a,
            mass_mDa=r["mass_mDa"],
            shaft_A=r["shaft_A"],
            near_shaft=True,
            within_budget=True,
            peak_mdeg=None if a == "unresolved" else 39.0,
        )
        for name, a in zip(t.NAMES, ("unresolved", "passed", "failed"), strict=True)
        for r in (drawings[name],)
        for u in (r["carbon_sha256"],)
    }
    motion = {}
    for name, motor, duty in product(t.NAMES, t.MOUNTS, t.power.SERVICES):
        ok = (name, motor, duty) not in {("CD", "closer", "torque"), ("CD", "closer", "both")}
        n = 64 if duty == "both" else 32
        torque = 990 if name != "CD" else (918 if duty == "speed" else 740)
        motion.setdefault(name, {}).setdefault(motor, {})[duty] = dict(
            qualified=ok,
            starts=n,
            passing_both=n - int(not ok),
            guaranteed_pN_nm=torque if ok else None,
        )
    return dict(drawings=drawings), response, motion


def test_joint_scores_only_complete_designs():
    plan, response, motion = synthetic()
    results = t.joined(plan, response, motion)
    assert results["winners"]["both"] == dict(
        eligible_mountings=1, guaranteed_pN_nm=740, designs=[["CD", "fixed"]]
    )
    assert results["winners"]["speed"]["designs"] == [["CD", "fixed"], ["CD", "closer"]]
    assert results["drawings"]["light"]["mounts"]["fixed"]["speed"] is None
    for row in response.values():
        row["status"] = "failed"
    assert t.joined(plan, response, motion)["winners"]["speed"]["designs"] == []


def test_changed_body_or_mismatched_scores():
    plan, response, motion = synthetic()
    x = motion["CD"]["fixed"]["both"]
    for k, v in [
        ("qualified", False),
        ("starts", 32),
        ("guaranteed_pN_nm", 919),
        ("passing_both", 63),
        ("guaranteed_pN_nm", float("nan")),
    ]:
        old = x[k]
        x[k] = v
        with pytest.raises(ValueError):
            t.joined(plan, response, motion)
        x[k] = old
    response[plan["drawings"]["stiff"]["carbon_sha256"]]["mass_mDa"] += 1
    with pytest.raises(ValueError, match="Different gear"):
        t.joined(plan, response, motion)


def test_exact_launch_inventory():
    s = m.f.settings()
    draws = {k: dict(mounts=dict.fromkeys(t.MOUNTS)) for k in t.NAMES}
    with pytest.raises(ValueError, match="Missing motion group"):
        t.measurements(dict(drawings=draws, load_pN_nm=925), s, [])


def test_frozen_inputs_and_contact_region():
    if not m.PLAN.exists():
        pytest.skip("Compact schedule has not been recorded yet")
    plan, rigs = m.setup()
    m.check(m.PLAN, plan)
    assert len(rigs) == 6
    assert len({r.machine.follower.inertia for r in rigs.values()}) == 3
    assert len({m.s.outside(r.machine.follower, 32) for r in rigs.values()}) == 1
    assert len({r.span for r in rigs.values()}) == 2


def test_recompute_compact_runs():
    if not m.MOTION.exists():
        pytest.skip("Waiting for the repeated launches")
    plan, rigs = m.setup()
    rows = m.drive.read(m.RAW, m.LIMIT)
    stamp = m.digest(m.PLAN)
    result = m.confirm(plan, stamp, rigs, rows)
    assert result["launches"] == result["repeated"] == 768
    m.check(m.MOTION, result)
    # A bad label on an intact speed record reaches the group equality check.
    first = rows[0]["records"]
    label = first[0]["start"]
    first[0]["start"] = first[1]["start"]
    with pytest.raises(ValueError, match="start labels"):
        m.confirm(plan, stamp, rigs, rows)
    first[0]["start"] = label
    # Swapping motor types fails earlier. Torque records have no speed schedule.
    first.reverse()
    with pytest.raises(KeyError, match="pitch_ps"):
        m.confirm(plan, stamp, rigs, rows)


def test_joint_release():
    if not m.RESULT.exists():
        pytest.skip("Waiting for both complete studies")
    result = m.grade(
        m.s.read(m.PLAN),
        m.digest(m.PLAN),
        m.s.read(m.MOTION),
        m.digest(m.MOTION),
        m.s.read(m.b.RESULT),
    )
    m.check(m.RESULT, result)


def test_masks_stay_on_the_same_motor_mount_and_start(monkeypatch):
    cfg = m.f.settings()
    coarse, fine = sorted(cfg["panels"], key=cfg["panels"].get, reverse=True)

    def reading(key):
        uid, mount, panel, tooth, motor, start = key
        lost = (
            uid == "light"
            and tooth == 0
            and start == "cold_reverse"
            and (
                (mount == "fixed" and panel == fine and motor == "speed")
                or (mount == "closer" and panel == coarse and motor == "torque")
            )
        )
        return dict(
            ok=not lost,
            passed=not lost,
            blocked=False,
            mean_torque_pN_nm=730.0 if motor == "torque" else 880.0,
            power_nW=10.0,
            supply_eV=60.0,
            output_eV=None if lost else 33.0,
            status="completed",
        )

    panels = {}
    for a in product(t.NAMES, t.MOUNTS, (coarse, fine)):
        panels[a] = {
            k: reading(a + k)
            for k in product(cfg["tooth_indices"], cfg["drivers"], cfg["conditions"])
        }
    monkeypatch.setattr(t.rim, "observations", lambda *args: panels)
    plan = dict(
        drawings={name: dict(mounts=dict.fromkeys(t.MOUNTS)) for name in t.NAMES}, load_pN_nm=925
    )
    out = t.measurements(plan, cfg, [])
    assert out["CD"]["closer"]["both"]["guaranteed_pN_nm"] == 730.0
    original = out["light"]["fixed"]
    assert original["speed"]["first_only"] == 1
    assert original["torque"]["qualified"]
    adjusted = out["light"]["closer"]
    assert adjusted["torque"]["second_only"] == 1
    assert adjusted["speed"]["qualified"]
    assert adjusted["both"]["vs_reference"] == dict(gained=0, lost=1, shared=63, neither=0)
    assert adjusted["both"]["vs_fixed"] == dict(gained=1, lost=1, shared=62, neither=0)
    assert original["both"]["guaranteed_pN_nm"] is None
    assert adjusted["both"]["guaranteed_pN_nm"] is None
    assert adjusted["both"]["mean_work_with_zeros_eV"] == 33 * 63 / 64
