"""Freeze the six physical drawings, matched drives and sector fixtures before measurement."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from atompile import crossed_gears as score
from atompile.fetch import digest
from nanollm.workshop import crossed_teeth as gears

if __package__:
    from . import service_motion as service
else:
    import service_motion as service

f, m = gears.f, gears.m
static, encode = service.static, service.encode
op = static.op
RULE = Path("configs/crossed-gears.json")
PIN = "4a9ac6543f87ccb2c89511c1570b8b0e26572f1b3bb8d68b4a261c5eaf6d06de"
PLAN = Path("reports/crossed-gears-plan.json")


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
    words = score.PROGRAMS
    controls = {
        "uniform": read("reports/tooth-patterns.json")["drawings"][words["uniform"]]["drawing"],
        "indexed": read("reports/motion-proposals.json")["drawings"][words["indexed"]],
    }
    old = read("reports/load-paths-plan.json")
    drawings, meshes = gears.cross(rule, old, controls)
    return settings, kernels, drawings, meshes


def fixture(rotor):
    front = service.exterior(rotor)
    contacts = [op.p.panel.common(op.p.model.Fixture.build(rotor, i)) for i in op.api.design.ANGLES]
    fields = {k: op.api.field(rotor.atoms.numbers, rotor.atoms.xyz, k) for k in op.api.GROUPS}
    return dict(
        exterior=len(front),
        sha256=hashlib.sha256(front.tobytes()).hexdigest(),
        contacts=contacts,
        fields=fields,
    )


def springs(rotor, refs):
    result = op.spring(rotor)
    estimates = {}
    for pair, sign in static.a.AXES:
        tag = static.a.key(pair, sign)
        y, extra = static.a.response(
            result["stiffness_A2"][pair], *(refs[n][tag] for n in static.a.CALIBRATION)
        )
        estimates[tag] = dict(deflection_mdeg=y, extrapolated=extra)
    return dict(**result, estimates=estimates)


def sources():
    libs = (
        score,
        score.parents,
        score.launches,
        score.motion,
        score.motion.g,
        score.motion.g.brake,
        gears,
        m,
        m.s,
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
    settings, kernels, drawings, meshes = inputs(simulate)
    known = read(op.PLAN)
    baseline = read(static.PLAN)
    if baseline["torques"]["middle"] != score.MIDDLE:
        raise ValueError("Different service torque")
    mounts = {}
    profiles = {}
    for name in score.NAMES:
        rotor = meshes[name].follower
        body, code = score.SCHEDULE[name]
        view = fixture(rotor)
        if encode(view) != encode(mounts.setdefault(code, view)):
            raise ValueError("Different fixtures across bodies for " + code)
        profiles[name] = dict(
            body=body,
            program=code,
            mass_mDa=drawings[name]["mass_mDa"],
            follower_atoms=len(rotor.atoms),
            **springs(rotor, baseline["calibration"]),
        )
    if len({q["sha256"] for q in mounts.values()}) != 2:
        raise ValueError("Missing tooth contrast")
    record = dict(
        version="crossed-gears-plan-1",
        rules=PIN,
        script=digest(Path(__file__)),
        code=sources(),
        driver_kernels=kernels,
        simulator=static.p.original.LIBRARY,
        nominal_pN_nm=score.MIDDLE,
        positions=[list(score.motion.indices(j)) for j in range(score.motion.POSITIONS)],
        drawings=drawings,
        profiles=profiles,
        fixtures=mounts,
        limits=known["limits"],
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
    for name, q in plan["fixtures"].items():
        print(name, q["exterior"], q["sha256"])


if __name__ == "__main__":
    main()
