"""Take one nominee below 121,900 Da into the original Split Drive fixture."""

from __future__ import annotations

from pathlib import Path

from . import second_loads as force
from . import split_drive as prior

s = force.s
drive, light = prior.drive, prior.light
PIN = s.PIN
OUT = Path("reports/second-drive.json")
RAW = OUT.with_suffix(".json.gz")
MASS = 121_984_124
METHODS = force.contest.METHODS


def settings():
    cfg = s.settings()
    parent = prior.settings()
    if (
        cfg["sources"][str(prior.CONFIG)] != prior.PIN
        or cfg["start"]["name"] != s.START
        or cfg["start"]["mass_mDa"] != MASS
        or parent["brake_pN_nm"] != cfg["service"]["torque_pN_nm"]
        or any(s.formula(i)[-1] >= cfg["limit_mDa"] for i in s.LOSSES)
    ):
        raise ValueError("Changed parent, drive or mass limit")
    return cfg


def history(name, loss, tickets):
    if set(tickets) != {s.key(*item) for item in s.groups()} or any(
        set(t) != set(METHODS) for t in tickets.values()
    ):
        raise ValueError("Require all nomination records")
    found = {}
    for parent, n in s.groups():
        methods = [k for k in METHODS if tickets[s.key(parent, n)][k] == name]
        if methods:
            if n != loss or parent in found:
                raise ValueError("Mismatch between geometry and nomination")
            found[parent] = methods
    if not found:
        raise ValueError("No starting wheel for this drawing")
    return found


def panel(picks, report, ref):
    decision = force.grade(picks, report["drawings"], report["results"])
    if decision != report["decision"] or ref != s.START:
        raise ValueError("Different signed test results or comparison")
    name = decision["selected"]
    job = picks["jobs"][name]
    parents = history(name, job["loss"], picks["tickets"])
    names = [name]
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
        or mass not in {s.formula(i)[-1] for i in s.LOSSES}
        or not name.startswith("second-")
        or force_row["returned"] not in range(n, 9)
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
