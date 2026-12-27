"""Recover the constant and exchanged torque comparisons from four small tables."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from atompile import pitch
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.mechanics import EV_TO_PN_NM

RESULT = Path("reports/bevel-open-loop.json")
REPORT = Path("reports/bevel-open-loop-controls.json")
ROOT = Path("artifacts/experiments")


def equal(a, b):
    return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-11)


def mae(outputs):
    return math.fsum(abs(1 - v) for v in outputs) / len(outputs)


def read_one(run, rows, feedback):
    name = run["run"]
    method = run["method"]
    parent = feedback[run["parent_run"]]
    donor = run["donor_run"]
    crossed = method == "crossed"
    first = 49 if crossed else 1
    if (
        parent.method != "instant"
        or method not in ("constant", "crossed")
        or name != parent.name.removesuffix("instant") + method
        or run["step_fs"] != parent.step_fs
        or run["load_pn_nm"] != parent.load_pn_nm
        or run["reference_gain"] != parent.gain
        or run["bias"] != parent.bias
        or run["limit"] != parent.limit
        or run["interval_ps"] != 0.5
        or run["steps_per_block"] * parent.step_fs != 250
        or len(rows) != 72
        or run["intervals"] != 72
        or run["switch_ps"] != first * 0.5
        or run["inherited_blocks"] != (97 if crossed else 0)
        or not equal(
            run["original_torque_ev"],
            parent.decisions[first].command * parent.load_pn_nm / EV_TO_PN_NM,
        )
    ):
        raise ValueError("Unexpected motor history")
    if crossed:
        source = feedback.get(donor)
        if (
            source is None
            or source.method != "instant"
            or parent.load_pn_nm != -810
            or parent.load_pn_nm != source.load_pn_nm
            or source.step_fs == parent.step_fs
        ):
            raise ValueError("Wrong donor")
    elif donor is not None:
        raise ValueError("Unexpected donor")
    start = 2 * run["steps_per_block"]
    outputs = []
    previous = 1.0
    changed = 0
    for i, r in enumerate(rows):
        original = parent.decisions[i]
        command = 1.25
        if crossed:
            command = (source.decisions[i] if i >= first else original).command
        if (
            r["run"] != name
            or r["method"] != method
            or r["start_step"] != i * start
            or r["end_step"] != (i + 1) * start
            or r["time_ps"] != i * 0.5
            or r["scheduled"] != (not crossed or i >= first)
            or r["command"] != command
            or not equal(r["average"], previous)
            or not all(math.isfinite(r[k]) for k in ("instant", "drive", "output"))
        ):
            raise ValueError("Disordered readings or wrong command sequence")
        if i <= first and not (
            equal(r["instant"], original.reading.instant)
            and equal(r["average"], original.reading.average)
        ):
            raise ValueError("Readings changed before the intervention")
        if i < first and not all(equal(r[k], v) for k, v in vars(original.outcome).items()):
            raise ValueError("Motion changed before the intervention")
        previous = r["drive"]
        changed += int(not equal(command, original.command))
        outputs.append(r["output"])
    return dict(changed_commands=changed, full=mae(outputs), after=mae(outputs[49:]))


def paired(feedback, new):
    keys = {f"p59-{s}-{u}-" for s in ("coarse", "refined") for u in ("forward", "reverse")}
    if set(feedback) != {k + a for k in keys for a in ("instant", "average")} or set(new) != {
        k + "constant" for k in keys
    } | {k + "crossed" for k in keys if "-reverse-" in k}:
        raise ValueError("Missing or repeated drive")
    means = {}
    pairs = []
    for step in ("coarse", "refined"):
        errors = {}
        for sign in ("forward", "reverse"):
            prefix = f"p59-{step}-{sign}-"
            controlled = [r.outcome.output for r in feedback[prefix + "instant"].decisions]
            errors[sign] = new[prefix + "constant"]["full"] - mae(controlled)
            if sign == "reverse":
                pair = [mae(controlled[49:]), new[prefix + "crossed"]["after"]]
                pairs.append(pair if step == "coarse" else pair[::-1])
        means[step] = 0.5 * (errors["forward"] + errors["reverse"])
    (a, b), (c, d) = pairs
    return dict(
        constant_minus_instant=means,
        cells=pairs,
        commands=((b - a) + (d - c)) / 2,
        history_and_step=((c - a) + (d - b)) / 2,
        total=d - a,
    )


def recover(prior, db):
    feedback = {t.name: t for t in pitch.trajectories(prior)}
    windows = defaultdict(list)
    for batch in db.batches("intervals", "train"):
        for row in batch.to_pylist():
            windows[row["run"]].append(row)
    new = {}
    for batch in db.batches("runs", "train"):
        for run in batch.to_pylist():
            name = run["run"]
            if name in new or name not in windows:
                raise ValueError("Duplicate run or missing intervals")
            new[name] = read_one(run, windows.pop(name), feedback)
    if windows:
        raise ValueError("Unclaimed intervals")
    out = paired(feedback, new)
    ref = json.loads(RESULT.read_bytes())["comparison"]
    cross = ref["crossover"]["output_mae"]
    if any(
        ref["constant"][step]["mean_output_mae"]["instant"] != value
        for step, value in out["constant_minus_instant"].items()
    ) or any(out[k] != cross[k] for k in ("cells", "history_and_step", "commands", "total")):
        raise ValueError("Interval comparison differs from full force trajectories")
    return dict(
        feedback=prior.sha256,
        intervention=db.sha256,
        script=digest(Path(__file__)),
        reader=digest(Path(pitch.__file__)),
        reference=digest(RESULT),
        runs=new,
        comparison=out,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--pitch-sha256", required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    prior = Snapshot(a.root / "bevel-pitch", sha256=a.pitch_sha256)
    db = Snapshot(a.root / "bevel-open-loop", sha256=a.sha256)
    result = recover(prior, db)
    if a.verify or REPORT.exists():
        if json.loads(REPORT.read_bytes()) != result:
            raise ValueError("Changed readings, torques or outcomes")
    else:
        atomic_json(REPORT, result)
    print(REPORT, digest(REPORT), result["comparison"])


if __name__ == "__main__":
    main()
