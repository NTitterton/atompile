"""Refit a three-seed placement selector on CPU using only two AtomPile supplements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.numpy import save

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import cycle_game as game
from nanollm.gears import cycle_picker as pick
from nanollm.gears import screen
from nanollm.gears.cycle_inputs import Inputs
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import cycle_policy as train

ROOT = Path("artifacts/experiments")
INPUTS = ROOT / "cycle-inputs"
ARCHIVE = ROOT / "cycle-play"


def header(snapshot, key):
    p = referenced(snapshot.root, snapshot.files, f"provenance/{key}.json")
    return json.loads(p.read_bytes())


def verify_recipe(cfg):
    if (
        tuple(cfg["seeds"]) != pick.SEEDS
        or cfg["rank"] != pick.RANK
        or cfg["clip"] != pick.CLIP
        or cfg["temperature"] != 1
        or cfg["hidden"] != pick.HIDDEN
        or cfg["screen_anchor"] != pick.ANCHOR
    ):
        raise ValueError("Different architecture or inference settings")


def rewards(menus, rows):
    results = []
    for obs, row in zip(menus, rows, strict=True):
        if obs != game.ProposalSet.from_row(row):
            raise ValueError("Cycle Play has a different prompt or different proposals")
        results.append(game.delivery(row))
    return np.asarray(results, dtype=np.float64)


def convert(data):
    return train.Observations.from_views(data.requests, torch.from_numpy(data.hidden))


def load(inputs, play):
    recipe = header(inputs, "recipe")
    config = recipe["training"]
    verify_recipe(config)
    if (
        header(inputs, "columns") != list(screen.COLUMNS)
        or header(play, "rule") != game.RULE
        or header(inputs, "proposals") != header(play, "proposals")
    ):
        raise ValueError("Mismatched Cycle Inputs and Cycle Play")
    data = Inputs.read(inputs, "train")
    x = convert(data)
    info = header(inputs, "observations")
    if data.sha256 != info["splits"]["train"]["sha256"]:
        raise ValueError("Wrong frozen training states")
    signals = rewards(
        data.requests, (row for b in play.batches("episodes", "train") for row in b.to_pylist())
    )
    feedback = train.Feedback(signals, config)
    return (
        config,
        header(inputs, "linear"),
        x,
        feedback,
        dict(
            inputs=inputs.sha256,
            play=play.sha256,
            states=data.sha256,
            labels=fingerprint(signals.tolist()),
            prompts=fingerprint([q.id for q in data.requests]),
        ),
    )


def combine(branch, weights):
    if tuple(weights) != pick.SEEDS:
        raise ValueError("Missing or reordered seeds")
    keys = pick.shapes(branch)
    if any(set(w) != set(keys) for w in weights.values()):
        raise ValueError("Incorrect checkpoint tensors")
    joined = {k: np.stack([w[k] for w in weights.values()]) for k in keys}
    pick.CyclePicker(branch, joined)
    return save(joined)


def fit(branch, objective, cfg, initial, x, feedback):
    verify_recipe(cfg)
    if branch not in pick.BRANCHES or objective not in cfg["objectives"]:
        raise ValueError("Expected one of the three objectives and two input types")
    weights = {}
    logs = {}
    for seed in pick.SEEDS:
        model = train.Policy(branch, cfg, initial, seed)
        curve = list(train.run(model, x, feedback, objective, seed))
        state = {k: v.numpy() for k, v in model.state_dict().items()}
        weights[seed] = state
        logs[str(seed)] = dict(parameters=sum(p.numel() for p in model.parameters()), curve=curve)
        print(seed, curve[-1]["greedy"], sum(r["duels"] for r in curve), "duels", flush=True)
    return combine(branch, weights), logs


def predict(model, data):
    rows = {}
    for q, h in zip(data.requests, data.hidden, strict=True):
        result = model.choose(q, hidden=h if model.branch == "joint" else None)
        rows[q.id] = dict(code=result.code, probabilities=list(result.probabilities))
    return rows


def fit_archive(args, inputs, play):
    settings, w, x, feedback, proof = load(inputs, play)
    raw, logs = fit(args.branch, args.objective, settings, w, x, feedback)
    target = args.out
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        root = Path(temp) / "fit"
        root.mkdir()
        path = root / "policy.safetensors"
        path.write_bytes(raw)
        saved = dict(
            branch=args.branch,
            objective=args.objective,
            sha256=digest(path),
            sources=proof,
            history=logs,
            settings=settings,
            torch=str(torch.__version__),
        )
        atomic_json(root / "fit.json", saved)
        # The test table is first read after all weights are frozen. It contains no outcomes.
        test = Inputs.read(inputs, "test")
        if test.sha256 != header(inputs, "observations")["splits"]["test"]["sha256"]:
            raise ValueError("Different test states")
        model = pick.CyclePicker.open(path, branch=args.branch, sha256=saved["sha256"])
        choices = predict(model, test)
        atomic_json(root / "choices.json", choices)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        root.rename(target)
    print(saved["sha256"], len(choices), "frozen choices", fingerprint(choices))


def archive(path, sha256, name):
    if sha256 is None:
        sha256 = json.loads((Path("reports") / (name + ".json")).read_bytes())["sha256"]
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise ValueError("Supply an independent snapshot hash")
    return Snapshot(path, sha256=sha256)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "out", type=Path, help="New directory for policy.safetensors, fit.json and choices.json"
    )
    p.add_argument("--branch", choices=pick.BRANCHES, default="joint")
    p.add_argument("--objective", choices=("duel", "direct", "imitate"), default="duel")
    p.add_argument("--inputs", type=Path, default=INPUTS)
    p.add_argument("--play", type=Path, default=ARCHIVE)
    p.add_argument("--inputs-sha256")
    p.add_argument("--play-sha256")
    args = p.parse_args()
    if (
        args.out.exists()
        or args.out.is_symlink()
        or any(args.out.resolve().is_relative_to(d.resolve()) for d in (args.inputs, args.play))
    ):
        p.error("Use a fresh output directory outside the datasets")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit_archive(
        args,
        archive(args.inputs, args.inputs_sha256, "cycle-inputs"),
        archive(args.play, args.play_sha256, "cycle-play"),
    )
