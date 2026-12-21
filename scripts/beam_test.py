"""Replay long trajectories on the rotating components taken from gears_on_beam.mmp."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import beam, dynamics
from nanollm.gears.kinetic import STATES, assess
from nanollm.posttrain.moving_arena import MovingBrief


def source_digest(config):
    h = hashlib.sha256(config.read_bytes())
    root = Path(beam.__file__).parent
    for path in [
        Path(__file__),
        *(
            root / name
            for name in (
                "beam.py",
                "parts.py",
                "dynamics.py",
                "kinetic.py",
                "contact.c",
                "trajectory.c",
            )
        ),
    ]:
        h.update(path.read_bytes())
    return h.hexdigest()


def position(source, brief, label):
    if label == "original":
        return dict(span=source.span, axial=source.axial, clock=source.clock)
    chosen = brief.physical(label)
    return dict(span=chosen["span_angstrom"], axial=chosen["axial_angstrom"], clock=chosen["clock"])


def execute(source, spec, brief, origin, case):
    span = origin["span"] + case.get("span_delta", 0)
    axial = origin["axial"] + case.get("axial_delta", 0)
    load = case.get("load_pn_nm", brief.load)
    step = case.get("dt_ps", spec["dt_ps"])
    period = case.get("pitch_ps", brief.pitch)
    count = spec["pitches"]
    cold = case.get("cold", False)
    try:
        run = dynamics.drive(
            source.mesh,
            span,
            axial,
            origin["clock"],
            load,
            pitch_ps=period,
            dt=step,
            pitches=count,
            scale=case.get("scale", 1.0),
            cold=cold,
            phase=0 if case.get("as_placed") else None,
            fast=True,
        )
    except ValueError as err:
        if str(err) not in {
            "No initial collision-free mesh",
            "Initial load is outside the engagement",
            "Unresolved initial load",
        }:
            raise
        return dict(
            status="unseated",
            reason=str(err),
            admissible=False,
            accurate=False,
            utility=-1.0,
            steps=0,
        ), None
    m = run.metrics
    full = math.ceil(period * (count + 0.5 * cold) / step)
    obs = {
        key: np.asarray(value if value is not None else np.nan)
        for key, value in m.items()
        if key not in ("mesh", "status")
    }
    obs["state"] = np.asarray(STATES.index(m["status"]))
    obs["completion"] = np.asarray(m["steps"] / full)
    score, valid, accurate = assess(obs, brief.support, brief.goal)
    m.update(admissible=bool(valid), accurate=bool(accurate), utility=float(score))
    return m, run.trace


def check(source, plan, brief, label, folder, recipe, workers):
    origin = position(source, brief, label)
    folder = folder / label
    folder.mkdir(parents=True, exist_ok=True)
    info = dict(
        input_sha256=source.report["source_sha256"],
        program=label,
        axes=origin,
        trajectory_columns=dynamics.COLUMNS,
        recipe=recipe,
    )

    def test(entry):
        name, case = entry
        file = folder / (name + ".json")
        data = folder / (name + ".npy")
        if file.exists():
            record = json.loads(file.read_bytes())
            if (
                record["recipe"] != recipe
                or record["input_sha256"] != info["input_sha256"]
                or record["axes"] != origin
                or record["case"] != case
                or record["program"] != label
                or record["trace_sha256"] is not None
                and digest(data) != record["trace_sha256"]
            ):
                raise ValueError("Changed beam test input or existing trace")
            return name, record["result"]
        result, trace = execute(source, plan, brief, origin, case)
        checksum = None
        if trace is not None:
            tmp = data.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.save(f, trace, allow_pickle=False)
            tmp.replace(data)
            checksum = digest(data)
        atomic_json(file, dict(**info, case=case, result=result, trace_sha256=checksum))
        print(
            label,
            name,
            result["status"],
            result["admissible"],
            result.get("delivery_fraction"),
            result.get("peak_reaction_nn"),
            flush=True,
        )
        return name, result

    with ThreadPoolExecutor(max_workers=workers) as jobs:
        table = dict(jobs.map(test, plan["cases"].items()))
    usable = [v["delivery_fraction"] for v in table.values() if v["accurate"]]
    summary = dict(
        cases=len(table),
        completed=sum(v["status"] == "completed" for v in table.values()),
        admissible=sum(v["admissible"] for v in table.values()),
        work_balance_pass=sum(v["accurate"] for v in table.values()),
        median_delivery_if_accurate=float(np.median(usable)) if usable else None,
        worst_utility=min(v["utility"] for v in table.values()),
        mean_utility=float(np.mean([v["utility"] for v in table.values()])),
        steps=sum(v["steps"] for v in table.values()),
    )
    report = dict(**info, summary=summary, cases=table)
    atomic_json(folder / "report.json", report)
    print(label, summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("programs", nargs="+")
    p.add_argument("--config", type=Path, default=Path("configs/beam.json"))
    p.add_argument("--out", type=Path, default=Path(".local/beam"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    plan = json.loads(args.config.read_bytes())
    source = beam.recover()
    brief = MovingBrief(**plan["brief"])
    if (
        plan["version"] != "beam-v1"
        or source.mesh.key != brief.mesh
        or plan["pitches"] != source.mesh.follower.teeth
    ):
        raise ValueError("Wrong test or gear ratio")
    atomic_json(
        Path("reports/beam-reference.json"), dict(**source.report, contact=source.contact())
    )
    for label in args.programs:
        check(source, plan, brief, label, args.out, source_digest(args.config), args.workers)
