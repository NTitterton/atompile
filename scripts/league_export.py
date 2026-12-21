"""Export both predeclared duel policies and replay them on unlabeled player inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import fit_cycles as compact
import league_learn as learner
import league_results as scoring
import numpy as np
from safetensors.numpy import load_file

from atompile.fetch import digest
from nanollm.gears import cycle_picker as pick
from nanollm.gears.cycle_inputs import Inputs
from nanollm.gears.tournament import fingerprint

NAME = "league-export.json"


def files(folder, branch):
    return folder / f"cycle-{branch}.safetensors"


def saved(folder, branch, config, weights, fits):
    source = folder / fits["context"]
    if learner.panel.read(source / "plan.json") != fits["plan"]:
        raise ValueError("Different weights directory")
    states = {}
    for seed in pick.SEEDS:
        key = f"{branch}.duel.{seed}"
        record = fits["arms"][key]
        path = source / (key + ".safetensors")
        learner.restore(path, record, branch, config, weights, seed)
        states[seed] = load_file(path)
    return compact.combine(branch, states)


def compare(model, data, pred):
    branch = model.branch
    label = branch + ".duel"
    selected = {}
    delta = 0.0
    for i, (q, h) in enumerate(zip(data.requests, data.hidden, strict=True)):
        choice = model.choose(q, hidden=h if branch == "joint" else None)
        truth = pred["choices"][q.id]
        values = np.array([pred["probabilities"][f"{label}.{s}"][i] for s in pick.SEEDS])
        difference = float(np.max(np.abs(values - choice.members)))
        if (
            not np.isfinite(difference)
            or difference > 1.0e-11
            or choice.code != truth[label]
            or any(
                q.codes[np.round(p, 10).argmax()] != truth[f"{label}.{s}"]
                for p, s in zip(choice.members, pick.SEEDS, strict=True)
            )
        ):
            raise ValueError("Different probabilities or placements")
        selected[q.id] = choice.code
        delta = max(delta, difference)
    return dict(
        requests=len(selected),
        scores=len(selected) * len(pick.SEEDS) * 5,
        selections=fingerprint(selected),
        max_delta=delta,
    )


def run(a):
    pin = learner.panel.read(a.reports / "cycle-inputs.json")["sha256"]
    source = compact.archive(a.inputs, pin, "cycle-inputs")
    data = Inputs.read(source, "test")
    fits = learner.check_fit(a.reports)
    pred_file = a.reports / learner.CHOICES
    spec, choices = scoring.predictions(a.reports, pred_file)
    pred = learner.panel.read(pred_file)
    cfg = spec["training"]
    compact.verify_recipe(cfg)
    info = compact.header(source, "observations")
    if (
        spec != compact.header(source, "recipe")
        or list(choices) != [q.id for q in data.requests]
        or data.sha256 != info["splits"]["test"]["sha256"]
        or fits["plan"]["train"] != info["splits"]["train"]["input"]
        or pred["inputs"] != info["splits"]["test"]["input"]
    ):
        raise ValueError("Different observation population")
    ref = a.reports / NAME
    out = dict(
        context=fits["context"],
        inputs=source.sha256,
        fits=digest(a.reports / learner.FITS),
        predictions=digest(pred_file),
        seeds=list(pick.SEEDS),
        policies={},
    )
    if a.verify:
        recorded = json.loads(ref.read_bytes())
    else:
        a.out.mkdir(exist_ok=True, parents=True)
    for branch in pick.BRANCHES:
        path = files(a.out, branch)
        if a.verify:
            sha = recorded["policies"][branch]["sha256"]
        else:
            raw = saved(a.root, branch, cfg, compact.header(source, "linear"), fits)
            sha = hashlib.sha256(raw).hexdigest()
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(raw)
        model = pick.CyclePicker.open(path, branch=branch, sha256=sha)
        verdict = compare(model, data, pred)
        print(branch, sha, verdict)
        # Numerical reductions can differ slightly between processors.
        verdict.pop("max_delta")
        out["policies"][branch] = dict(sha256=sha, bytes=path.stat().st_size, **verdict)
    if a.verify:
        if out != recorded:
            raise ValueError("Different export receipt")
    else:
        learner.panel.source.write_once(ref, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=learner.ROOT)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--inputs", type=Path, default=compact.INPUTS)
    p.add_argument("--out", type=Path, default=Path("weights"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(f.resolve()) for f in (a.inputs, a.reports, a.root)):
        p.error("Do not write weights inside the archive or results")
    run(a)
