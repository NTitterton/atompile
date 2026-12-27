"""Vary only the last seating digits in two inspected nominal Full Turns trajectories."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import joint_records as rec
import numpy as np
import turn_nominal as nominal

from atompile.fetch import digest
from nanollm.gears import dynamics, transfer
from nanollm.gears.tournament import fingerprint
from nanollm.mechanics import EV_TO_PN_NM

study = nominal.study
ROOT = Path("runs/turn-phase")
OUT = Path("reports/turn-phase.json")
HALF = 0.001 / 2**14
OFFSETS = {"original": 0.0, "low": -1.0, "left": -0.5, "right": 0.5, "high": 1.0}
LABELS = (*OFFSETS, "bisect")
SIZES = (5, 2.5, 1.25, 0.625)


def torque(mesh, setup, phase):
    pose = mesh.poses(0, setup.clock + phase, setup.span, setup.axial)
    return float(mesh.contacts(pose, scale=setup.scale)[5] * EV_TO_PN_NM + setup.load)


def initial(mesh, setup, center):
    def residual(t):
        return torque(mesh, setup, t)

    phases = {key: center + HALF * d for key, d in OFFSETS.items()}
    lo, hi = phases["low"], phases["high"]
    if not residual(lo) >= 0 >= residual(hi):
        raise ValueError("Seating interval does not bracket zero torque")
    for _ in range(24):
        t = (lo + hi) * 0.5
        if residual(t) > 0:
            lo = t
        else:
            hi = t
    phases["bisect"] = (lo + hi) * 0.5
    return {k: dict(phase=t, residual_pn_nm=residual(t)) for k, t in phases.items()}


def inventory(plan, prior):
    return {
        code: initial(
            plan.mesh, plan.jobs[m, SIZES[0]][0], prior[m, SIZES[0]]["initial_phase_teeth"]
        )
        for code, m in nominal.motions(plan).items()
    }


def check(plan, prior, points, recompute):
    if points.keys() != nominal.motions(plan).keys():
        raise ValueError("Missing placement")
    for code, m in nominal.motions(plan).items():
        setup = plan.jobs[m, SIZES[0]][0]
        phases = points[code]
        center = prior[m, SIZES[0]]["initial_phase_teeth"]
        if set(phases) != set(LABELS):
            raise ValueError("Missing phase")
        for k in LABELS:
            t, r = phases[k]["phase"], phases[k]["residual_pn_nm"]
            if k == "bisect":
                if not center - HALF <= t <= center + HALF or not abs(r) < 1e-6:
                    raise ValueError("Unresolved equilibrium")
            elif t != center + HALF * OFFSETS[k]:
                raise ValueError("Unexpected offset")
            if not math.isfinite(r) or (
                recompute and abs(torque(plan.mesh, setup, t) - r) > 1.0e-7
            ):
                raise ValueError("Inconsistent seating torque")
        if not phases["low"]["residual_pn_nm"] >= 0 >= phases["high"]["residual_pn_nm"]:
            raise ValueError("Expected opposite signs")


def jobs(plan):
    for h in SIZES:
        for label in LABELS:
            for code, m in nominal.motions(plan).items():
                yield (code, m, h, label)


def measure(mesh, setup, t):
    trial = dynamics.drive(
        mesh,
        setup.span,
        setup.axial,
        setup.clock,
        setup.load,
        pitch_ps=setup.pitch,
        scale=setup.scale,
        cold=setup.cold,
        pitches=setup.pitches,
        dt=setup.dt,
        fast=True,
        phase=t,
    )
    n = round(setup.pitch / setup.dt)
    if setup.cold or not math.isclose(n * setup.dt, setup.pitch):
        raise ValueError("Expected integral warm pitches")
    ends = []
    for start in range(0, len(trial.trace) - 1, n):
        window = trial.trace[start : start + n + 1]
        peak = int(np.argmax(window[:, 9]))
        ends.append(
            dict(
                at_step=start + peak, peak_nn=float(window[peak, 9]), end_teeth=float(window[-1, 4])
            )
        )
    return dict(metrics=trial.metrics, pitches=ends)


def validate(plan, prior, points, job, row):
    code, m, h, label = job
    setup, brief = plan.jobs[m, h]
    if row["job"] != list(job) or row["setup"] != setup.token:
        raise ValueError("Reordered seating trials")
    trial, pitches = row["metrics"], row["pitches"]
    t = points[code][label]["phase"]
    if trial["initial_phase_teeth"] != t or label == "original" and trial != prior[m, h]:
        raise ValueError("Different initial condition or missed reproduction")
    result = study.rt.regrade(trial, setup, brief, plan.mesh)
    n = round(setup.pitch / setup.dt)
    steps = trial["steps"]
    if (
        not pitches
        or len(pitches) != math.ceil(steps / n)
        or max(p["peak_nn"] for p in pitches) != trial["peak_reaction_nn"]
        or any(
            not i * n <= p["at_step"] <= min((i + 1) * n, steps)
            or not 0 <= p["peak_nn"] < math.inf
            or not math.isfinite(p["end_teeth"])
            for i, p in enumerate(pitches)
        )
    ):
        raise ValueError("Inconsistent peak samples")
    return result["admissible"]


def profile(plan, prior, points, rows):
    groups = {}
    for job, row in zip(jobs(plan), rows, strict=True):
        passed = validate(plan, prior, points, job, row)
        code, _, h, label = job
        key = f"{code}-{h}"
        samples = groups.setdefault(key, {})
        samples[label] = dict(
            passed=passed,
            status=row["metrics"]["status"],
            peak_nn=row["metrics"]["peak_reaction_nn"],
            delivery=row["metrics"]["delivery_fraction"],
            support_exceeded=row["metrics"]["peak_reaction_nn"] > plan.jobs[job[1], h][1].support,
        )
    results = {}
    for key, samples in groups.items():
        peaks = [r["peak_nn"] for r in samples.values()]
        results[key] = dict(
            passed=sum(s["passed"] for s in samples.values()),
            min_nn=min(peaks),
            max_nn=max(peaks),
            support_exceeded=sum(s["support_exceeded"] for s in samples.values()),
            samples=samples,
        )
    return results


def context(plan, build):
    if digest(study.OUT) != nominal.BASE:
        raise ValueError("Expected the published panel")
    return dict(
        source=plan.source,
        build=build,
        script=digest(Path(__file__)),
        nominal=digest(Path(nominal.__file__)),
        turns=nominal.BASE,
        half_width_teeth=HALF,
        offsets=OFFSETS,
        steps_fs=list(SIZES),
        extra_bisections=24,
    )


def gather(plan, prior, ctx, create):
    def one(job, write):
        code, m, h, label = job
        path = ROOT / f"{code}-{h}-{label}.json"
        key = plan.jobs[m, h][0]
        if write and not path.exists():
            data = measure(plan.mesh, key, ctx["points"][code][label]["phase"])
            value = dict(job=list(job), setup=key.token, **data)
            validate(plan, prior, ctx["points"], job, value)
            rec.ensure(
                path, dict(context=fingerprint(ctx), row=value, digest=fingerprint(value)), True
            )
            print(code, h, label, value["metrics"]["peak_reaction_nn"], flush=True)
        item = rec.load(path)
        if item["context"] != fingerprint(ctx) or item["digest"] != fingerprint(item["row"]):
            raise ValueError("Changed settings or measurement")
        validate(plan, prior, ctx["points"], job, item["row"])
        return item["row"]

    return rec.collect(ROOT, ctx, list(jobs(plan)), one, create)


def report(plan, prior, meta, points, rows, recompute):
    check(plan, prior, points, recompute)
    return dict(
        context=meta,
        points=points,
        summary=profile(plan, prior, points, rows),
        rows=rows,
        digest=fingerprint(rows),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=study.DATA)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    cli.add_argument("--check-contact", action="store_true")
    cli.add_argument("command", choices=("run", "assemble", "verify"))
    args = cli.parse_args()
    plan = study.Plan.load(args.dataset)
    build, prior = study.read(plan)
    meta = context(plan, build)
    if args.command == "verify":
        saved = rec.load(args.out)
        points, rows = saved["points"], saved["rows"]
    else:
        if transfer.compiled() != build:
            raise ValueError("Use the same integrator as the phase controls")
        points = inventory(plan, prior)
        check(plan, prior, points, True)
        rows = gather(
            plan,
            prior,
            dict(meta=meta, points=points),
            args.workers if args.command == "run" else 0,
        )
        if args.command == "run":
            return
    proof = report(plan, prior, meta, points, rows, args.check_contact)
    rec.ensure(args.out, proof, args.command == "assemble")
    print(args.out, digest(args.out))


if __name__ == "__main__":
    main()
