"""Inspect every training action and the size of gains and losses by installation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile import repair_effects as analysis
from atompile.fetch import digest
from nanollm.workshop import one_tooth_inputs as source
from nanollm.workshop.body_cuts import encode
from nanollm.workshop.tooth_scan import write_once

if __package__:
    from . import combination_ranks as common
else:
    import combination_ranks as common

TRAIN = "5053a1ef58de20f5d8711db263f44ecea958932fd844f61357eda3329acd90c7"
PINS = {
    "plain": "803007bac8bc7f1cf41a454261a4146a749d1963209106860d71422db6fc5716",
    "guided": "5cc8fb6eaf3be55eba31081db6c17e29bf6b653b2d12c2ff7786c2a141314fd5",
}
REPORT = Path("reports/repair-effects.json")
g = analysis.game


def read(folder, packaged, mode, estimates, costs):
    path = Path("reports") / f"one-tooth-fit-{mode}.json"
    if path.is_symlink() or digest(path) != PINS[mode]:
        raise ValueError("Changed training receipt")
    doc = json.loads(path.read_bytes())
    info = doc["run"]
    if (
        doc["mode"] != mode
        or doc["training"] != TRAIN
        or doc["rows"] != len(costs)
        or info["training"] != TRAIN
        or info["mode"] != mode
    ):
        raise ValueError("Different training inputs")
    if packaged:
        root = (folder if mode == "guided" else folder / "plain") / "logits"
    else:
        root = folder / ("one-tooth-" + mode)
    if root.is_symlink():
        raise ValueError("Linked training scores")
    raw = common.load(root / "base.safetensors", info["base"])
    if set(raw) != {"base"} or raw["base"].shape != (len(costs), 72):
        raise ValueError("Missing base scores")
    baseline = raw["base"]
    prior = g.prior(mode, estimates, 1)
    designs = {role: [] for role in common.ROLES}
    for seed in common.SEEDS:
        path = (
            root / f"{seed}-scores.safetensors"
            if packaged
            else root / str(seed) / "scores.safetensors"
        )
        scores = common.load(path, info["seeds"][str(seed)]["files"]["scores.safetensors"])
        if set(scores) != set(designs) | {"tester"}:
            raise ValueError("Missing participant")
        for role, values in scores.items():
            ref = doc["training_metrics"][f"{role}-{seed}"]
            if role == "tester":
                attack = g.strategy.attack(values, baseline[:, 64:]).argmax(1)
                if np.bincount(attack, minlength=8).tolist() != ref["frequency"]:
                    raise ValueError("Changed opponent")
                continue
            act = g.logits(values - baseline[:, :64], prior).argmax(1)
            check = g.summary(act, costs, 1)
            if any(ref[k] != v for k, v in check.items()):
                raise ValueError("Incorrect training decisions")
            designs[role].append(act)
    return {k: np.stack(v) for k, v in designs.items()}


def study(folder, packaged):
    est, costs, _ = source.training(TRAIN)
    additive = est.max(2).argmin(1)
    result = {}
    for mode in PINS:
        choices = read(folder, packaged, mode, est, costs)
        for role, ids in choices.items():
            result[mode + "/" + role] = analysis.effects(
                costs, additive, ids, 1, g.q.game.BANDS["train"]
            )
    return dict(
        version="one-tooth-effects-1",
        training=TRAIN,
        fits=PINS,
        code=digest(Path(__file__)),
        analysis=digest(Path(analysis.__file__)),
        hardest=analysis.loads(costs, 1),
        relative_to_additive=result,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--models", type=Path)
    mode.add_argument("--package", type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--record", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.record and REPORT.exists():
        cli.error("Use a new file for recording")
    doc = study(args.models or args.package, args.package is not None)
    write_once(REPORT, encode(doc), args.verify)
    print(digest(REPORT))


if __name__ == "__main__":
    main()
