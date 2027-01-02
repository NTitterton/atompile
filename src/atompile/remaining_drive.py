"""Admit at most one fully passing new exchange to the unchanged Two Atoms motor test."""

from __future__ import annotations

from pathlib import Path

from . import refill_drive as fixture
from . import remaining_exchanges as study

s = study.s
REFERENCE = fixture.REFERENCE
OUT = Path("reports/remaining-drive.json")
RAW = OUT.with_suffix(".json.gz")


def settings():
    report = study.settings()
    cfg = fixture.settings()
    if (
        report["sources"][str(fixture.prior.OUT)] != cfg["sources"][str(fixture.prior.OUT)]
        or report["sources"][str(s.CONFIG)] != s.PIN
        or report["experiment"]["max_mass_mDa_exclusive"] != 121_900_000
    ):
        raise ValueError("Different motor control or mass threshold")
    return cfg


def panel(plan, report):
    if (
        report["plan"] != study.stamp(plan)
        or report["previous"] != plan["previous"]
        or report["protocol"] != study.PIN
    ):
        raise ValueError("Different static experiment")
    decision = report["decision"]
    grade = study.grade(plan, decision["by_design"])
    name = grade["selected"]
    if (
        study.encode(grade) != study.encode(decision)
        or not grade["primary"]
        or name not in plan["new"]
        or grade["all_eight"][0] != name
    ):
        raise ValueError("Require the registered first complete pass among new exchanges")
    job = plan["jobs"][name]
    row = report["results"][name]
    mass = s.formula(job["group"])[-1]
    if (
        job["group"] not in study.GROUPS
        or mass >= 121_900_000
        or mass != row["mass_mDa"]
        or row["passed"] is not True
        or row["successes"] != 8
        or row["returned"] != 8
        or row["valid"] != 8
        or row["nominal_pN_nm"] != 1070
        or row["fallback"] is not False
    ):
        raise ValueError("Require eight valid signed passes and returns")
    return dict(
        selected=name,
        group=job["group"],
        parent=s.START,
        reference=REFERENCE,
        measure=[name],
        mass_mDa=mass,
        static=8,
        carbon_sha256=job["carbon_sha256"],
    )
