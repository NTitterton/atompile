"""Train a 75-action output adapter and freeze choices from one Full Turns snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint
from nanollm.gears import turn_arrays as ta
from nanollm.posttrain import turn_policy as policy

CONFIG = "903ff2acc5f06f17f98a97b675fbfb88724be1e35fb5cd7324bbdc8c0b86b12c"
ARMS = ("full.league", "full.sft", "full.direct", "short.transfer", "short.sft", "short.league")
ARCHIVE = Path("artifacts/experiments/full-turns")


def protocol(archive):
    def path(key):
        return referenced(archive.root, archive.files, f"provenance/{key}.json")

    spec = path("full-policy")
    if digest(spec) != CONFIG:
        raise ValueError("Incompatible fitting protocol")
    mapping = json.loads(path("actions").read_bytes())
    if tuple(mapping["codes"]) != ta.CODES or tuple(mapping["cycles"]["names"]) != ta.CASES:
        raise ValueError("Different action layout")
    return json.loads(spec.read_bytes())


def syllabus(cfg, arm):
    if arm not in ARMS:
        raise ValueError("Unexpected training arm")
    stages = cfg["runs"].get(arm)
    define = {"short": "short", "full": "cycles"}
    supervisor = stages["sft"] if stages else arm.split(".")[0]
    return (
        {"train": define[supervisor], "play": define[stages["reward"]]}
        if stages
        else {"train": define[supervisor]}
    )


def inputs(archive, role):
    prompts = ta.read(archive, role, "prompts").to_pylist()
    ids = [row["id"] for row in prompts]
    if len(set(ids)) != len(ids) or any(q["id"] != fingerprint(q["prompt"]) for q in prompts):
        raise ValueError("Expected unique, unmodified questions")
    return ids, policy.Inputs.read(ta.read(archive, role, "states"), ids)


def prepared(archive, schedule):
    if list(schedule) not in (["train"], ["train", "play"]) or not set(schedule.values()) <= {
        "cycles",
        "short",
    }:
        raise ValueError("Expected supervision optionally followed by play")
    states, outcomes, seen = {}, {}, set()
    for role, horizon in schedule.items():
        ids, obs = inputs(archive, role)
        if seen.intersection(ids):
            raise ValueError("Repeat fitting prompt")
        seen.update(ids)
        state = ta.unpack(horizon, ta.read(archive, role, horizon), ids)
        states[role] = obs
        outcomes[role] = policy.Outcomes(state["delivery"])
    return states, outcomes, seen


def train(out, arm, cfg, states, outcomes):
    scale = states["train"].scale()
    for seed in cfg["seeds"]:
        net = policy.initialize(cfg, seed, scale)
        stats = {}
        for role in states:
            if role == "train":
                updates = policy.supervise(net, states[role], outcomes[role], cfg, seed)
            else:
                updates = policy.play(
                    net, states[role], outcomes[role], cfg, seed, duel=cfg["runs"][arm]["duel"]
                )
            epochs = list(updates)
            name = f"{role}-{seed}.safetensors"
            target = out / name
            save_file(net.state_dict(), str(target))
            frozen = policy.initialize(cfg, seed, scale)
            frozen.load_state_dict(load_file(target), strict=True)
            if any(
                not torch.equal(p, q)
                for p, q in zip(net.parameters(), frozen.parameters(), strict=True)
            ):
                raise ValueError("Save or restore failed")
            stats[role] = dict(file=name, sha256=digest(target), curve=epochs)
            print(arm, seed, role, epochs[-1]["train_delivery"], flush=True)
            net = frozen
        yield seed, stats, net


def choices(models, states):
    probabilities = [policy.forecast(net, states)[0].astype(np.float64) for net in models]
    return [ta.CODES[i] for i in policy.preferred(np.mean(probabilities, 0))]


def fit(archive, out, arm):
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(archive.root):
        raise ValueError("Choose a fresh folder outside the dataset")
    cfg = protocol(archive)
    schedule = syllabus(cfg, arm)
    x, feedback, seen = prepared(archive, schedule)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        path = Path(temp) / "fit"
        path.mkdir()
        history, models = {}, []
        for seed, stats, net in train(path, arm, cfg, x, feedback):
            history[str(seed)] = stats
            models.append(net)
        # No validation or test grade is required, even when the optimizer has stopped.
        decisions = {}
        for role in ("validation", "test"):
            ids, state = inputs(archive, role)
            if seen.intersection(ids):
                raise ValueError("Repeated evaluation question")
            seen.update(ids)
            answers = choices(models, state)
            saved = path / (role + ".json")
            atomic_json(saved, dict(zip(ids, answers, strict=True)))
            decisions[role] = dict(
                questions=len(ids), distinct=len(set(answers)), sha256=digest(saved)
            )
        epochs = [
            epoch
            for stages in history.values()
            for stage in stages.values()
            for epoch in stage["curve"]
        ]
        log = dict(
            dataset=archive.sha256,
            policy=arm,
            scale=x["train"].scale(),
            protocol=CONFIG,
            script=digest(Path(__file__)),
            implementation=digest(Path(policy.__file__)),
            torch=str(torch.__version__),
            schedule=schedule,
            seeds=history,
            duels=sum(r.get("duels", 0) for r in epochs),
            updates=sum(r["updates"] for r in epochs),
            decisions=decisions,
        )
        atomic_json(path / "training.json", log)
        path.rename(out)
    print(log["duels"], "duels", log["updates"], "updates", decisions, flush=True)
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dataset", type=Path, default=ARCHIVE)
    parser.add_argument("--sha256", required=True, help="Trusted digest of manifest.json")
    parser.add_argument("--policy", choices=ARMS, default=ARMS[0])
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    fit(Snapshot(args.dataset, sha256=args.sha256), args.out, args.policy)
