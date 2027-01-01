"""A separately registered motion test for one Split Paths nominee and its parents."""

from __future__ import annotations

from pathlib import Path

from . import light_drive as light
from . import split_loads as force
from .fetch import digest

s = force.s
drive = light.drive
CONFIG = Path("configs/split-drive.json")
PIN = "3b27eb819c2781b28028325a269e4d77fef7c1782e4803fa7e9d002ae83ce334"
OUT = Path("reports/split-drive.json")
RAW = OUT.with_suffix(".json.gz")


def settings():
    cfg = light.read(CONFIG, PIN, 16000)
    for name, sha in cfg["sources"].items():
        p = Path(name)
        if p.is_symlink() or not p.is_file() or digest(p) != sha:
            raise ValueError("Unexpected Split Drive prerequisite " + name)
    ref = cfg["reference"]
    mount = drive.location(ref, light.ARM, {ref: cfg["mount_index"]})
    if (
        ref not in s.STARTS
        or cfg["sources"][str(s.CONFIG)] != s.PIN
        or cfg["sources"][str(light.CONFIG)] != light.PIN
        or cfg["mount_index"] != light.MOUNT
        or mount != (cfg["span_A"], cfg["axial_A"], "every2", cfg["windows"])
        or cfg["interval_ps"] != drive.base.TIME
        or cfg["handoff_ps"] != drive.control.fb.CUTOFF
        or cfg["supply_eV_per_interval"] != drive.base.seat.CAP
        or cfg["control_ps"] != 2
        or (cfg["motor_pN_nm"], cfg["brake_pN_nm"]) != (535, 1070)
        or tuple(cfg["directions"]) != drive.DIRECTIONS
        or cfg["openings"] != len(drive.POSITIONS)
        or cfg["steps_fs"] != [5, 1.25]
        or tuple(drive.STEPS) != ("5fs", "1.25fs")
    ):
        raise ValueError("Changed start, drive or integration rules")
    return cfg


def history(name, loss, tickets):
    if set(tickets) != {s.key(*item) for item in s.groups()} or any(
        set(t) != set(s.NOMINEES) for t in tickets.values()
    ):
        raise ValueError("Require all nomination records")
    found = {}
    for parent, n in s.groups():
        methods = [k for k in s.NOMINEES if tickets[s.key(parent, n)][k] == name]
        if methods:
            if n != loss or parent in found:
                raise ValueError("Mismatch between geometry and nomination")
            found[parent] = methods
    if not found:
        raise ValueError("No starting wheel for this drawing")
    return found


def panel(picks, report, ref):
    decision = force.grade(picks, report["drawings"], report["results"])
    if decision != report["decision"] or ref not in s.STARTS:
        raise ValueError("Different signed test results or comparison")
    name = decision["selected"]
    job = picks["jobs"][name]
    parents = history(name, job["loss"], picks["tickets"])
    names = [name] + sorted(set(parents) - {ref})
    status = decision["by_design"][name]
    return dict(
        selected=name,
        parents=parents,
        reference=ref,
        measure=names,
        mass_mDa=s.formula(job["loss"])[-1],
        static=status["successes"],
        diagnostic=decision["diagnostic"],
        carbon_sha256=status["carbon_sha256"],
    )


def summarize(name, force_row, marks):
    mass = force_row["mass_mDa"]
    n = force_row["successes"]
    if (
        type(n) is not int
        or n not in range(9)
        or force_row["passed"] is not (n == 8)
        or force_row["nominal_pN_nm"] != 1070
        or mass not in {light.MASS, *(s.formula(i)[-1] for i in s.OFFSETS)}
        or (mass == light.MASS) != (name in s.STARTS)
    ):
        raise ValueError("Wrong static grade or mass")
    pairs = light.paired(name, marks)
    results = drive.aggregate(pairs, mass)
    steps = sum(r["steps"] for r in marks.values())
    extra = sum(r["controller_steps"] for r in marks.values())
    if (
        len(marks) != 64
        or results["attempts"] != 32
        or not 0 <= steps <= drive.LIMITS[1] // 16
        or not 0 <= extra <= min(steps, drive.EXTRA[1] // 12)
    ):
        raise ValueError("Different drive budget")
    return dict(
        mass_mDa=mass,
        static=n,
        returned=force_row["returned"],
        motion=results,
        joint_pass=n == 8 and results["passing"] == 32,
        steps=steps,
        controller_steps=extra,
    )
