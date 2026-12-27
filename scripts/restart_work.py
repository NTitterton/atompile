"""Account for work, member forces and peak site charges on all recorded restarts."""

from __future__ import annotations

import argparse
from pathlib import Path

import launch_audit
import numpy as np
import restart_results as results

from atompile.fetch import digest
from nanollm.bevel import work
from nanollm.gears.tournament import fingerprint, save

OUTPUT = Path("reports/bevel-restart-work.json")


def update(peak, field, step):
    """Keep the first frame and lowest site index on an exact tie."""
    if field.ndim != 1 or not field.size or not np.isfinite(field).all():
        raise ValueError("Malformed site field")
    index = int(np.abs(field).argmax())
    value = float(field[index])
    if peak is None or abs(value) > abs(peak["value"]):
        return dict(step=step, atom=index, value=value)
    return peak


def branch(system, frames, steps, members):
    rows = []
    identity = []
    previous = None
    maxima = [dict(force_ev_a=None, charge_e=None) for _ in range(members)]
    for k, (field, row, stored) in enumerate(frames):
        if (
            k > steps
            or len(field.force) != members
            or len(field.charge) != (0 if members == 1 else members)
        ):
            raise ValueError("Different frame or member count")
        identity.append(results.member_fields(field, row, stored))
        position = work.Position(stored["x"], stored["v"], field.force, field.energy, row)
        if previous is not None:
            rows.append(work.step(system, previous, position))
        for m, peak in enumerate(maxima):
            peak["force_ev_a"] = update(
                peak["force_ev_a"], np.linalg.norm(field.force[m], axis=-1), k
            )
            if len(field.charge):
                peak["charge_e"] = update(peak["charge_e"], field.charge[m], k)
        previous = position
    if len(rows) != steps:
        raise ValueError("Missing increments")
    defects = np.array([r["member_defect_ev"] for r in rows])
    for m, peak in enumerate(maxima):
        i = int(np.abs(defects[:, m]).argmax())
        peak["endpoint_defect_ev"] = dict(step=i + 1, value=float(defects[i, m]))
    return dict(data_sha256=fingerprint(identity), balance=work.summary(rows), members=maxima)


def local(root, job):
    script = results.experiment
    _, system, _ = script.start(root, job)
    return system, ((f, r, s) for _, _, f, r, s, _ in script.walk(root, job))


def study(root, sha, *, folder=None):
    report = results.base.read(results.REPORT)
    if sha:
        import restart_package as pkg

        db = pkg.Snapshot(pkg.DEST if folder is None else folder, sha256=sha)
        initial = pkg.inputs(db)
    runs = {}
    for job in results.r.jobs():
        if sha:
            data = initial[job.run]
            system = pkg.engine(job, data)
            frames = pkg.replay_steps(db, job, system, data)
        else:
            system, frames = local(root, job)
        item = branch(system, frames, job.steps, 4 if job.model == "ensemble" else 1)
        if item["data_sha256"] != report["runs"][job.name]["outcome"]["data_sha256"]:
            raise ValueError("Different positions or predictions from the paired results")
        item["use"] = {"ensemble": "extrapolation_diagnostic", "airebo": "reference_continuation"}[
            job.model
        ]
        runs[job.name] = item
        print(job.name, item["balance"]["residual_ev"], flush=True)
    return dict(
        results=digest(results.REPORT),
        runner=digest(Path(__file__)),
        work=digest(Path(work.__file__)),
        runs=runs,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--sha256", help="Read the public Bevel Restart snapshot")
    args = cli.parse_args()
    result = study(results.experiment.ROOT, args.sha256)
    if args.verify:
        if not launch_audit.close(results.base.read(OUTPUT), result):
            raise ValueError("Different work audit")
    else:
        save(OUTPUT, result)


if __name__ == "__main__":
    main()
