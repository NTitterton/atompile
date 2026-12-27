"""Estimate force work on four frozen chords of the first restarted gear trajectory."""

from __future__ import annotations

import argparse
import shutil
from contextlib import nullcontext
from pathlib import Path

import launch_audit
import numpy as np
import restart_gear as driver

from atompile.fetch import digest
from nanollm.bevel import forcecheck, restart, work
from nanollm.bevel import launch_checks as checks
from nanollm.gears.tournament import save

PIN = "890e27def34e0aeea181e52cc353e40809482aa72b216ecdde9d7921f809084e"
PLAN = Path("configs/bevel-work.json")
REPORT = Path("reports/bevel-work.json")
POINTS = Path("runs/bevel-work")
base = driver.base


def plan():
    cfg = base.read(PLAN)
    if digest(PLAN) != PIN or cfg["restart"] != restart.PIN:
        raise ValueError("Changed force-work design")
    return cfg


def source():
    cfg = plan()
    (job,) = (k for k in restart.jobs() if k.name == cfg["job"])
    return job


def location(step, index):
    return f"step-{step:03}-{index:02}.json"


def field_note(field, x, dx):
    return dict(
        input=checks.hash_arrays(x),
        prediction=forcecheck.array_hash(field.energy, field.force, field.charge),
        energy_ev=field.energy.tolist(),
        projection_ev=work.projected(field.force, dx).tolist(),
        peak_charge_e=np.max(np.abs(field.charge), axis=1).tolist(),
        peak_force_ev_a=np.max(np.linalg.norm(field.force, axis=-1), axis=1).tolist(),
    )


def evaluate(system, frames, interior):
    cfg = plan()
    n = max(cfg["divisions"])
    entries = {}
    defects = []
    previous = None
    peak = 0.0
    for i, (f, r, stored) in enumerate(frames):
        row = work.Position(stored["x"], stored["v"], f.force, f.energy, r)
        peak = max(peak, abs(float(r[11])))
        if i:
            a, left = previous
            item = work.step(system, a, row)
            defects.append(item)
            if i in cfg["steps"]:
                dx = row.x - a.x
                start = field_note(left, a.x, dx)
                finish = field_note(f, row.x, dx)
                points = [start]
                for k in range(1, n):
                    xyz = a.x + (k / n) * dx
                    point = interior(i, k, xyz, dx)
                    if checks.hash_arrays(xyz) != point["input"]:
                        raise ValueError("Different chord position")
                    points.append(point)
                points.append(finish)
                columns = work.quadrature(
                    [p["projection_ev"] for p in points], a.energy - row.energy, cfg["divisions"]
                )
                if not np.allclose(
                    columns[0]["trapezoid_error_ev"], item["member_defect_ev"], rtol=0, atol=1e-7
                ):
                    raise ValueError("Wrong force work at endpoints")
                entries[str(i)] = dict(original=item, points=points, errors=columns)
        previous = row, f
    if len(defects) != source().steps or len(entries) != len(cfg["steps"]):
        raise ValueError("Incomplete restart")
    return dict(
        protocol=PIN,
        runner=digest(Path(__file__)),
        calculation=digest(Path(work.__file__)),
        peak_residual_ev=peak,
        trace=work.summary(defects),
        chords=entries,
    )


def check(expected, result):
    if not launch_audit.close(expected, result):
        raise ValueError("Different path measurements")


def revisit(report, system, frames):
    """Verify the scalar observations using the released restart and stored interior projections."""

    def measured(i, k, x, dx):
        return report["chords"][str(i)]["points"][k]

    check(report, evaluate(system, frames, measured))


def study(root, dest, *, measure, reserve):
    job = source()
    path = root / job.name
    chain = base.read(path / "complete.json")
    if chain["last"] != plan()["chain"]:
        raise ValueError("Unexpected first restart")
    _, system, data = driver.start(root, job)
    engine = base.read(path / "run.json")["engine"]
    context = (
        driver.calculator(job.model, data["x"], forcecheck.CALIBRATION)
        if measure
        else nullcontext((engine, None))
    )
    with context as (recipe, predict):
        if engine != recipe:
            raise ValueError("Different force predictor")

        def interpolate(i, k, x, dx):
            address = dest / location(i, k)
            header = dict(
                protocol=PIN,
                engine=engine,
                step=i,
                index=k,
                source=checks.hash_arrays(x),
                runner=digest(Path(__file__)),
            )
            if not address.exists():
                if predict is None:
                    raise ValueError("Missing force at intermediate position")
                if shutil.disk_usage(dest).free < reserve + 2_000_000:
                    raise ValueError("Insufficient disk reserve")
                observed = predict(x)
                base.put(address, header, vars(observed))
                print(i, k, flush=True)
            origin, _, arrays = base.get(address)
            if origin != header:
                raise ValueError("Different predictor or geometry")
            return field_note(restart.Field(**arrays).validate(job.model), x, dx)

        frames = ((f, r, s) for _, _, f, r, s, _ in driver.walk(root, job))
        return evaluate(system, frames, interpolate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "audit", "replay"))
    p.add_argument("--root", type=Path, default=driver.ROOT)
    p.add_argument("--out", type=Path, default=POINTS)
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--sha256")
    a = p.parse_args()
    if not 0 <= a.reserve_gb < 1e5 or bool(a.sha256) != (a.action == "replay"):
        p.error("Use --sha256 only with replay and specify a valid disk reserve")
    if a.action == "replay":
        import restart_package as pkg

        db = pkg.Snapshot(pkg.DEST, sha256=a.sha256)
        job = source()
        initial = pkg.inputs(db)[job.run]
        system = pkg.engine(job, initial)
        revisit(base.read(a.report), system, pkg.replay_steps(db, job, system, initial))
    else:
        run = a.action == "run"
        if run:
            a.out.mkdir(parents=True, exist_ok=True)
        with base.claim(a.out) as taken:
            if not taken:
                raise ValueError("Another force-work check is running")
            data = study(a.root, a.out, measure=run, reserve=a.reserve_gb * 1e9)
        if run:
            save(a.report, data)
        else:
            check(base.read(a.report), data)
    print(digest(a.report))


if __name__ == "__main__":
    main()
