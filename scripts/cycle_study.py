"""Fit matched GPT-OSS output adapters. Only training decisions on 479 drives differ."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

import cycle_labels as labels
import numpy as np
import placement_score as score
import placement_study as study
import torch

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import adapter
from nanollm.posttrain.encode import ACTION_ID

DEFAULT = labels.TARGETS.parent
TARGETS = "3260adde5cbb8155411fb5d4943107438bfd1fc10d44d93a9cf0186bfe50ace3"
ARMS = ("robust_subset", "cycle_subset")


def recipe(root):
    protocol = labels.settings()
    cfg = json.loads(labels.ORIGINAL.read_bytes())
    options = protocol["training"]
    targets = json.loads((root / labels.TARGETS.name).read_bytes())
    if (
        targets != labels.prepare(targets["targets"], protocol)
        or targets["sha256"] != TARGETS
        or tuple(options["arms"]) != ARMS
        or options["seeds"] != cfg["seeds"]
    ):
        raise ValueError("Different training labels or seeds")
    files = [Path(__file__), Path(labels.__file__), Path(score.__file__)]
    return dict(
        version=protocol["version"],
        **{
            k: cfg[k]
            for k in ("base", "machines", "labels", "seeds", "sft", "rl", "selection", "bootstrap")
        },
        arms=options["arms"],
        protocol=protocol,
        targets=targets["sha256"],
        teaching=targets["summary"],
        sources={f.name: digest(f) for f in files},
    ), targets["targets"]


def relabel(train, records, spec):
    """Join on prompt ID and cross-check both original answers before changing a target."""
    wanted = {r["id"]: r for r in records}
    if len(wanted) != len(records) or int(train.solved.sum()) != spec["population"]:
        raise ValueError("Changed or repeated training examples")
    other = train.robust.clone()
    for i, row in enumerate(train.rows):
        if row.task != "drive" or not train.solved[i]:
            continue
        match = wanted.pop(row.id, None)
        if not match or row.split != "train":
            raise ValueError("Mismatch in drive cohort")
        old, stress = match["nominal_target"], match["robust_target"]
        target = match["cycle_target"]
        if (
            row.answer != old
            or int(train.robust[i]) != ACTION_ID[stress]
            or target not in row.actions
            or target != (old if match["difference"] > 0 else stress)
        ):
            raise ValueError("Changed supervised answer")
        other[i] = ACTION_ID[target]
    if (
        wanted
        or int((train.robust != other).sum()) != spec["changed"]
        or not train.allowed[torch.arange(len(train)), other].all()
    ):
        raise ValueError("Unexpected label changes")
    return other


def check_control(runs):
    original = json.loads(labels.PREVIOUS.read_bytes())
    wanted = {
        (r["seed"], stage): r["checkpoints"][stage]["sha256"]
        for r in original["runs"]
        if r["arm"] == ARMS[0]
        for stage in study.SELECTIONS
    }
    hashes = {
        (r["seed"], stage): r["weights"][stage]["sha256"]
        for r in runs
        if r["arm"] == ARMS[0]
        for stage in study.SELECTIONS
    }
    if hashes != wanted or len(hashes) != 9:
        raise ValueError("Control checkpoint differs from the first placement study")
    return len(hashes)


def fit(a):
    cfg, records = recipe(a.run)
    data = Snapshot(a.machines, sha256=cfg["machines"])
    robust = Snapshot(a.labels, sha256=cfg["labels"])
    head = adapter.Readout.load(study.states.FOLDER)
    batches = {k: study.inputs(data, k, head, a.states) for k in study.states.VALIDATION}
    train, valid, play = (batches[k] for k in ("train", "validation", "play"))
    if (len(train), len(valid), len(play)) != (14008, 1232, 13008):
        raise ValueError("Unexpected population")
    adapter.check_disjoint(train, valid, play)
    study.supervision(train, robust)
    targets = {ARMS[0]: train.robust, ARMS[1]: relabel(train, records, cfg["protocol"]["training"])}
    print("Verified paired targets", cfg["teaching"], flush=True)
    referee = study.games(data, valid, play)
    meta = dict(
        recipe=study.recipe(cfg),
        splits={k: b.identity for k, b in batches.items()},
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    context = fingerprint(meta)
    runs = []
    for arm in cfg["arms"]:
        train.robust = targets[arm]
        ids, _, target, soft = study.cohort(train, arm, cfg["sft"])
        if (
            len(ids) != cfg["protocol"]["training"]["population"]
            or target is not targets[arm]
            or soft is not None
        ):
            raise ValueError("Unexpected objective")
        for seed in cfg["seeds"]:
            runs.append(
                study.train_one(a.run, arm, seed, train, valid, play, referee, head, cfg, context)
            )
    lock = dict(
        phase="selected",
        machines=cfg["machines"],
        inputs=meta,
        context=context,
        runs=[dict(arm=r["arm"], seed=r["seed"], sha256=fingerprint(r)) for r in runs],
        ranking=study.ranking(runs, cfg),
    )
    path = a.run / "selection.json"
    labels.write_once(path, lock)
    sealed, saved = score.selected(a.run, cfg)
    if sealed != lock or saved != runs:
        raise ValueError("Cannot reconstruct locked adapters")
    print("Locked", digest(path), lock["ranking"], flush=True)
    print("Repeated control matches", check_control(saved), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=DEFAULT)
    p.add_argument("--labels", type=Path, default=Path("artifacts/experiments/robust"))
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--states", type=Path, default=study.states.STATES)
    args = p.parse_args()
    if any(
        args.run.resolve().is_relative_to(x.resolve())
        for x in (args.labels, args.machines, args.states, study.DEFAULT)
    ):
        p.error("Choose a new run directory")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with (args.run / ".fit.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args)
