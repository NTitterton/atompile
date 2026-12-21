"""Tooth changes at fixed installations, including a 32-tooth follower."""

from __future__ import annotations

import math
from dataclasses import asdict
from functools import lru_cache

import numpy as np

from nanollm.mechanics import EV_TO_PN_NM
from nanollm.posttrain.arena import grid_for
from nanollm.posttrain.moving_arena import CENTER, MovingBrief

from . import carve, dynamics, kinetic, moving, parts, tandem, transfer
from .mount_report import verify_trial

STOCK = (0, 0)
LARGE_MENU = (0, 7, 8, 9, 10, 50, 51, 52, 53, 54, 55, 57)
MESHES = ("S8-H16", "H16-S16", "S16-S32")


def end_rows(rotor, graph):
    """Recognize both edges of each end on the thicker, 32-tooth part."""
    if rotor.key != "S32" or rotor.teeth != 32:
        raise ValueError("Expected the thick S32 part")
    p = rotor.atoms.xyz
    r = np.linalg.norm(p[:, :2], axis=1)
    angle = np.arctan2(p[:, 1], p[:, 0]) / rotor.period
    eligible = (rotor.atoms.numbers == 6) & (r > r.max() - 9)
    center = np.angle(np.exp(2j * np.pi * angle[eligible]).mean()) / (2 * np.pi)
    tooth = np.rint(angle - center).astype(int) % rotor.teeth
    phase = (angle - center + 0.5) % 1 - 0.5
    by_family = {k: {} for k in ("upper-", "upper+", "lower-", "lower+")}
    c, h = graph
    for row in carve.paths(c, eligible, tooth):
        if len(row) != 5 or any(len(c[i]) + len(h[i]) != 4 for i in row):
            raise ValueError("Unexpected S32 row structure")
        ids = list(row)
        side = "upper" if p[ids, 2].mean() > 0 else "lower"
        sign = "+" if phase[ids].mean() > 0 else "-"
        family = by_family[side + sign]
        index = int(tooth[ids[0]])
        if index in family:
            raise ValueError("Ambiguous S32 row classification")
        family[index] = tuple(sorted(row))
    if any(len(rows) != rotor.teeth for rows in by_family.values()):
        raise ValueError("Missing rows on the thick follower")
    return {k: tuple(d[i] for i in range(rotor.teeth)) for k, d in by_family.items()}


@lru_cache(maxsize=4)
def variants(key):
    if key not in {"S8", "H16", "S16", "S32"}:
        raise ValueError("Unexpected rotor")
    rotor = parts.cad(key)
    if key != "S32":
        menu = carve.catalog(rotor)[0]
        if len(menu) != 44 or 0 not in menu:
            raise ValueError("Incompatible row language")
        return menu
    graph = carve.neighbors(rotor)
    rows = end_rows(rotor, graph)
    menu = {
        i: carve.cut(rotor, graph, rows, rec)
        for i, rec in enumerate(carve.PLAN)
        if set(rec) <= rows.keys()
    }
    unique = {v.removed.tobytes() for v in menu.values()}
    if tuple(menu) != LARGE_MENU or len(unique) != len(menu):
        raise ValueError("Unexpected S32 surface library")
    return menu


def choices(pair):
    if pair not in MESHES:
        raise ValueError("Not a held-out placement pair")
    return tuple(tuple(sorted(variants(p))) for p in pair.split("-"))


def mesh(pair, cuts):
    if len(cuts) != 2 or any(
        type(c) is not int or c not in menu for c, menu in zip(cuts, choices(pair), strict=True)
    ):
        raise ValueError("Unknown tooth edit")
    a, b = pair.split("-")
    return parts.Mesh(variants(a)[cuts[0]].part, variants(b)[cuts[1]].part)


def fixed_mount(brief, action):
    pos = brief.physical(action)
    return tandem.Mount(pos["span_angstrom"], pos["axial_angstrom"], pos["clock"])


def short_cases(brief, action):
    """Reconstruct the exact 36-point short test. Put the nominal observation first."""
    grid = grid_for(brief.mesh)
    x, y, _ = brief.point(action)
    li = moving.LOADS.index(brief.load)
    ti = moving.SPEEDS.index(brief.pitch)
    for i in [CENTER, *(j for j in range(kinetic.OFFSETS.shape[1]) if j != CENTER)]:
        dx, dy, dl, dt = map(int, kinetic.OFFSETS[:, i])
        yield (
            str(i),
            dict(
                start=0,
                span_delta=float(grid.span[x + dx] - grid.span[x]),
                axial_delta=float(moving.AXIAL[y + dy] - moving.AXIAL[y]),
                load_pn_nm=moving.LOADS[li + dl],
                pitch_ps=moving.SPEEDS[ti ^ dt],
            ),
            moving.DT,
        )


def conditions(plan, row, action, short):
    spec = MovingBrief(**row["brief"])
    if short:
        yield from short_cases(spec, action)
    else:
        yield from transfer.conditions(plan["config"], spec, row["slot"])


def engagement(gears, mount, case, fields, phases):
    """Share the same 701-pose scan across signed loads, as in the original motion table."""
    d, z = case["span_delta"], case["axial_delta"]
    load = case["load_pn_nm"]
    key = (d, z, load)
    if key not in phases:
        x, y = mount.span + d, mount.axial + z
        if (d, z) not in fields:
            fields[d, z] = gears.contacts(
                gears.poses(0, mount.clock + np.linspace(-0.35, 0.35, 701), x, y)
            )
        try:
            phases[key] = dynamics.initialize(
                gears, x, y, mount.clock, load / EV_TO_PN_NM, 1.0, field=fields[d, z]
            )
        except ValueError as err:
            if str(err) not in {
                "No initial collision-free mesh",
                "Initial load is outside the engagement",
                "Unresolved initial load",
            }:
                raise
            phases[key] = str(err)
    return phases[key]


def simulate(plan, row, action, cuts, short, *, existing=None):
    """Score a choice without modifying the span, axial offset or initial tooth."""
    brief = MovingBrief(**row["brief"])
    gears = mesh(brief.mesh, cuts)
    mount = fixed_mount(brief, action)
    program = [*cuts, mount.span, mount.axial, mount.clock]
    pitches = moving.PITCHES if short else math.lcm(gears.driver.teeth, gears.follower.teeth)
    rows = {}
    fields, phases = {}, {}
    request = asdict(brief)
    for name, case, dt in conditions(plan, row, action, short):
        if existing is not None:
            value = existing[name]
        elif short:
            phase = engagement(gears, mount, case, fields, phases)
            if isinstance(phase, str):
                value = dict(
                    status="unseated",
                    reason=phase,
                    admissible=False,
                    accurate=False,
                    utility=-1.0,
                    steps=0,
                )
            else:
                value = tandem.evaluate(
                    gears,
                    mount,
                    brief,
                    case,
                    pitches=pitches,
                    dt=dt,
                    phase=phase,
                )
        else:
            value = tandem.evaluate(gears, mount, brief, case, pitches=pitches, dt=dt)
        if value.get("mesh", gears.key) != gears.key:
            raise ValueError("Wrong edited rotor identities")
        verify_trial(
            value,
            program,
            case,
            dict(pitches=pitches, dt=dt),
            request,
            follower_teeth=gears.follower.teeth,
        )
        rows[name] = value
    if existing is not None and (rows != existing or list(rows) != list(existing)):
        raise ValueError("Different conditions or order")
    return rows


def verify_stock(row, anchor, records):
    """Unmodified gears must recover the earlier placement experiment."""
    values = list(records.values())
    expected = row["selected"][anchor]
    if (
        len(values) != 36
        or next(iter(records)) != str(CENTER)
        or values[0]["admissible"] != expected["short_nominal_pass"]
        or all(v["admissible"] for v in values) != expected["short_all_pass"]
        or not math.isclose(
            transfer.scores(values)["robust"], expected["short_utility"], abs_tol=2e-7
        )
    ):
        raise ValueError("Uncut cycle differs from the locked short screen")
