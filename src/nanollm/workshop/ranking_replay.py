"""Replay all three inference jobs from adapter bundles and the frozen checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch

from atompile.fetch import digest
from nanollm.posttrain import backbone

from . import ranking_package as pkg

p, r, c, fit = pkg.p, pkg.r, pkg.c, pkg.fit


def compare(obs, view, outputs, original, reference):
    """No tolerance on activations, logits, or tied choices."""
    data = {k: z.tolist() for k, z in outputs.items()}
    if data != original or c.describe(view, obs, data) != reference:
        raise ValueError("Different scores, permutation checks or choices")
    return dict(
        decisions=sum(len(v) for v in reference["choices"].values()),
        logits=sum(z.numel() for z in outputs.values()),
        policies=len(outputs),
        orders_verified=reference["orders_verified"],
    )


def loader(folder, original, view):
    if view == "original":
        return p.parameters(None, original, "original", None)

    def load(seed, role):
        return fit.fit.reader(pkg.weights(folder, view, seed, role))

    return load


@torch.no_grad()
def run(folder, original, checkpoints, *, sha256=None, guard=False):
    stamp = pkg.verify(folder, sha256)
    doc = fit.read(folder / "choices.json")
    training = fit.read(folder / "training.json")
    obs = pkg.observations(folder, doc)
    samples = fit.read(folder / "example.json")
    checks = {}
    with p.blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = p.blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        for view in c.VIEWS:
            prepared = p.readers(original, checkpoints, view, obs, training)
            codec, _, plan = prepared
            info = doc["runs"][view]["prefix"]
            if any(info[k] != v for k, v in p.enc.expected(plan).items()):
                raise ValueError("Different view or stack")
            load = loader(folder, original, view)
            outputs, note = p.calculate(net, prepared, view, check, load)
            if note["sha256"] != info["sha256"]:
                raise ValueError("Different activations")
            checks[view] = dict(
                **compare(obs, view, outputs, pkg.logits(folder, view), doc["views"][view]),
                inputs=plan["tokens"]["inputs"],
                activations=note["sha256"],
            )
            if view in c.rank.VIEWS:
                example = samples[view]
                item = obs[example["index"]]
                batch = p.enc.tokenize([item], codec, view)
                decision = pkg.player.query(
                    net, codec, batch, item, view, "league", r.seeds()[0], load, check
                )
                if example["decision"] != decision:
                    raise ValueError("Different individual example")
            del outputs
    return dict(
        model=stamp["sha256"],
        reference=p.original.tape.MODEL,
        choices=digest(folder / "choices.json"),
        source=digest(Path(__file__)),
        loader=digest(Path(pkg.__file__)),
        inference=digest(Path(pkg.player.__file__)),
        rows=len(obs),
        checks=checks,
        example=digest(folder / "example.json"),
    )
