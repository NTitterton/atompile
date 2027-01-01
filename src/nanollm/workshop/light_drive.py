"""Restore the selected atom sites without changing the S8 drive or its mounting."""

from __future__ import annotations

import numpy as np

from atompile import light_drive as rule

from . import common_drive as motor
from . import four_cuts as study


def body(slot, exterior):
    """Recover the whole wheel, including caps and mass, from the original integer sites."""
    parent, features = study.start()
    driver, stock = study.p.c.stock()
    spec = slot["drawing"]
    name = slot["selected"]
    old = stock.build(parent["removed"]).part
    sites = spec["removed"]
    stamp = rule.cut.edge.stamp(sites)
    part = stock.build(sites)
    pair = study.f.parts.Mesh(driver, part.part)
    desc = study.f.describe(study.f.Rig(name, pair))
    counts = list(study.p.composition(part.part))
    lost = [x - y for x, y in zip(features["composition"], counts, strict=True)]
    offset = part.checks["center_change_angstrom"]
    if (
        slot["protocol"] != rule.PIN
        or name != slot["order"][0]["name"]
        or stamp != slot["order"][0]["carbon_sha256"]
        or spec["carbon_sha256"] != stamp
        or spec["mass_mDa"] != desc["mass_mDa"]
        or desc["mass_mDa"] != rule.MASS
        or len(sites) != len(parent["removed"]) + 24
        or lost != [24, 8, 44]
        or not 0 <= offset <= 0.05
        or any(
            desc[k] != parent[k] for k in ("driver", "driver_atoms", "diameters_A", "envelope_A")
        )
        or not np.array_equal(exterior(old), exterior(part.part))
    ):
        raise ValueError("Unexpected sites, composition, surface or motion envelope")
    if slot["panel"] == "cuts":
        catalog = rule.source(rule.settings(), "four-cuts-list")["drawings"]["four"]
        expected = [
            x for x in catalog if x.get("carbon_sha256") == stamp and x["status"] == "eligible"
        ]
        if len(expected) != 1 or expected[0]["paths"] != spec["paths"]:
            raise ValueError("Unknown four-cut drawing")
        reference = expected[0]
    else:
        reference = spec
        if any(spec[k] != value for k, value in desc.items()):
            raise ValueError("Rebuilt a different pair")
    if reference["caps"] != len(part.caps) or reference["center_change_A"] != offset:
        raise ValueError("Changed cap placement or center")
    span, shift, _, _ = rule.drive.location(name, rule.ARM, {name: rule.MOUNT})
    return pair, dict(
        **desc,
        composition=counts,
        caps=len(part.caps),
        center_change_A=offset,
        carbon_sha256=stamp,
        box_A=motor.dimensions(pair, span, shift),
    )


def measurements(env, name, items, audit, encode):
    grades = {}
    release = {}
    config = {name: rule.MOUNT}
    for key, row in zip(rule.layout(name), items, strict=True):
        first = release.setdefault(key[2], encode(row["release"]))
        if first != encode(row["release"]):
            raise ValueError("Re-seated between time steps")
        grades.update(audit(env, row, key, config))
    pairs = rule.paired(name, grades)
    return grades, pairs


def contrast(scores, mass, control, control_mass):
    """Same positions and drive signs. Use both step sizes with a zero for a miss."""
    drive = rule.drive
    pair = drive.pair_delta(scores, control)
    a = drive.aggregate(scores, mass)
    b = drive.aggregate(control, control_mass)
    return dict(
        **pair,
        mass_saved_mDa=control_mass - mass,
        passes_gained=a["passing"] - b["passing"],
        mean_work_change_eV=a["mean_eV"] - b["mean_eV"],
        specific_work_change_eV_per_kDa=a["mean_eV_per_kDa"] - b["mean_eV_per_kDa"],
        mean_torque_change_pN_nm=a["torque_with_zeros_pN_nm"] - b["torque_with_zeros_pN_nm"],
    )
