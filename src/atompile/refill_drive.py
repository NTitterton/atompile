"""Test one eight-pass repair below 121,900 Da in the original Split Drive fixture."""

from __future__ import annotations

from pathlib import Path

from . import refill_loads as force
from . import split_drive as prior

s = force.s
drive, light = prior.drive, prior.light
PIN = s.PIN
OUT = Path("reports/refill-drive.json")
RAW = OUT.with_suffix(".json.gz")
REFERENCE = s.s.START
MASS = 121_984_124
METHODS = force.contest.METHODS


def settings():
    cfg = s.settings()
    parent = prior.settings()
    if (
        cfg["sources"][str(prior.CONFIG)] != prior.PIN
        or cfg["start"]["name"] != s.START
        or cfg["start"]["mass_mDa"] != 121_861_998
        or REFERENCE != "split-e5fe5d9e31f1"
        or parent["brake_pN_nm"] != cfg["conditions"]["torque_pN_nm"]
        or any(s.formula(i)[-1] >= cfg["conditions"]["max_mass_mDa_exclusive"] for i in s.GROUPS)
    ):
        raise ValueError("Changed parent, drive or mass limit")
    return cfg


def history(name, group, tickets):
    if set(tickets) != set(s.GROUPS) or any(set(v) != set(METHODS) for v in tickets.values()):
        raise ValueError("Missing nomination")
    if group not in tickets or any(name in v.values() for k, v in tickets.items() if k != group):
        raise ValueError("Mismatched repair group")
    votes = [k for k in METHODS if tickets[group][k] == name]
    if not votes and group != "restore":
        raise ValueError("A chosen exchange needs a nomination")
    return {s.START: votes}


def panel(picks, report, ref):
    decision = force.grade(picks, report["drawings"], report["results"])
    name = decision["selected"]
    if (
        decision != report["decision"]
        or ref != REFERENCE
        or not name
        or name not in decision["all_eight"]
    ):
        raise ValueError("Require an eight-pass design and the original reference")
    job = picks["jobs"][name]
    group = job["group"]
    if (name in picks["complete"]) != (group == "restore"):
        raise ValueError("Different restoration set")
    status = decision["by_design"][name]
    return dict(
        selected=name,
        group=group,
        parents=history(name, group, picks["tickets"]),
        reference=ref,
        measure=[name],
        mass_mDa=s.formula(group)[-1],
        static=status["successes"],
        carbon_sha256=status["carbon_sha256"],
    )


def summarize(name, force_row, marks):
    mass = force_row["mass_mDa"]
    n = force_row["successes"]
    if (
        type(n) is not int
        or n != 8
        or force_row["passed"] is not (n == 8)
        or force_row["nominal_pN_nm"] != 1070
        or mass not in {s.formula(i)[-1] for i in s.GROUPS}
        or not name.startswith("refill-")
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
