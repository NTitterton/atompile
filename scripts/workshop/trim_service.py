"""Freeze all 13 surface trims and the two mandatory motion cases before the load test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import trim_service as score
from atompile.fetch import digest
from nanollm.workshop import trim_candidates as gears

if __package__:
    from . import service_motion as service
else:
    import service_motion as service

f = gears.f
static, encode = service.static, service.encode
op = static.op
RULE = Path("configs/trim-service.json")
PIN = "11507cf1203d01e5d7348cbb0a480953fdb85edf8a3e6a2f87b87e8ca355279d"
PLAN = Path("reports/trim-service-plan.json")


def read(path):
    return json.loads(Path(path).read_bytes())


def inputs(simulate):
    rule = op.cycles.s.validate(RULE, PIN)
    parent = op.cycles.s.validate(service.RULE, service.PIN)
    for source in (rule, parent):
        if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in source["sources"].items()):
            raise ValueError("Changed geometry or simulation inputs")
    settings = score.settings(rule, f.settings(), parent)
    kernels = read(f.REUSED)["kernels"]
    if simulate and f.seal(parent["sources"][str(f.DRAWINGS)])["kernels"] != kernels:
        raise ValueError("Different integration kernels")
    rows = gears.candidates()
    checks = score.controls(rule, parent, read(static.OUT), read(gears.edge.RESULT), rows)
    return settings, kernels, rows, checks


def springs(row, refs):
    ks = dict(zip(static.a.PAIRS, row["k_A2"], strict=True))
    estimates = {}
    for pair, sign in static.a.AXES:
        tag = static.a.key(pair, sign)
        y, extra = static.a.response(ks[pair], *(refs[n][tag] for n in static.a.CALIBRATION))
        estimates[tag] = dict(deflection_mdeg=y, extrapolated=extra)
    return dict(stiffness_A2=ks, estimates=estimates)


def sources():
    libs = (
        score,
        score.parents,
        score.launches,
        score.motion,
        score.motion.g,
        score.motion.g.brake,
        gears,
        gears.arc,
        gears.edge,
        score.e,
        score.e.previous,
        f,
        f.c,
        f.game,
        f.parts,
        f.rows,
        f.rows.duty,
        f.rows.turn_live,
        f.rows.torque,
        f.rows.tandem,
        f.rows.dynamics,
        f.rows.audit,
        service,
        service.store,
        static,
        static.a,
        static.access,
        static.access.design,
        op,
        op.api,
        op.sectors,
        op.sectors.spring,
        op.p,
        op.p.model,
        op.p.panel,
        op.early,
        op.cycles,
    )
    files = {Path(lib.__file__).resolve() for lib in libs}
    by_name = {path.stem + "." + path.parent.name: digest(path) for path in files}
    if len(by_name) != len(files):
        raise ValueError("Nonunique code keys")
    return by_name


def prepare(simulate=False):
    settings, kernels, rows, checks = inputs(simulate)
    known = read(op.PLAN)
    baseline = read(static.PLAN)
    if baseline["torques"]["middle"] != score.MIDDLE:
        raise ValueError("Different service torque")
    drawings, meshes, outside = gears.assemble(rows, settings, service.exterior)
    fields = op.fixtures({k: v.follower for k, v in meshes.items()})
    if encode(fields) != encode(known["fields"]):
        raise ValueError("Changed original fixtures")
    profiles = {}
    for name, row in rows.items():
        profile = springs(row, baseline["calibration"])
        computed = op.spring(meshes[name].follower)["stiffness_A2"]
        if any(abs(computed[k] - v) > 1.0e-7 for k, v in profile["stiffness_A2"].items()):
            raise ValueError(f"Different spring measurements on {name}")
        profiles[name] = dict(
            mass_mDa=row["mass_mDa"], follower_atoms=drawings[name]["follower_atoms"], **profile
        )
    record = dict(
        version="trim-service-plan-1",
        rules=PIN,
        script=digest(Path(__file__)),
        code=sources(),
        driver_kernels=kernels,
        simulator=static.p.original.LIBRARY,
        nominal_pN_nm=score.MIDDLE,
        positions=[list(score.motion.indices(j)) for j in range(score.motion.POSITIONS)],
        drawings=drawings,
        profiles=profiles,
        fields=fields,
        common_teeth=outside,
        limits=known["limits"],
        controls=checks,
    )
    return service.Inputs(settings, meshes, record)


def locked(pin, simulate=False):
    saved = op.cycles.s.validate(PLAN, pin)
    result = prepare(simulate)
    if encode(result.record) != encode(saved):
        raise ValueError("Different gear or assignment")
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("validate", "record", "verify"))
    cli.add_argument("--reserve-gb", type=float, default=12)
    args = cli.parse_args()
    inputs = prepare(True)
    plan = inputs.record
    if args.phase != "validate":
        if args.phase == "record":
            f.budget(PLAN.parent, args.reserve_gb, 1_000_000)
            if PLAN.exists() or PLAN.is_symlink():
                cli.error("Use a new plan path")
        op.write_once(PLAN, encode(plan), args.phase == "verify")
        print(digest(PLAN))
    for name, q in plan["profiles"].items():
        print(
            name, q["mass_mDa"], [round(x["deflection_mdeg"], 4) for x in q["estimates"].values()]
        )

    print(plan["common_teeth"])


if __name__ == "__main__":
    main()
