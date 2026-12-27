"""Resident variant of the exact layer-streaming GPT-OSS computation."""

from __future__ import annotations

import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.rival import league, program

from . import blocks, contest, generate, onpolicy


class Resident(blocks.Weights):
    """Keep immutable packed tensors on device. Construct a fresh top block per editor."""

    def __init__(self, folder):
        super().__init__(folder)
        self.fixed = {}
        self.prefix = {}

    def tensor(self, key, *, rows=None):
        if rows is not None or not key.startswith("model.layers."):
            return super().tensor(key, rows=rows)
        if key not in self.fixed:
            self.fixed[key] = super().tensor(key)
        return self.fixed[key]

    def layer(self, i):
        if i == self.config.num_hidden_layers - 1:
            # Editor attaches fresh LoRA projections to the final attention module in place.
            return super().layer(i)
        if i not in self.prefix:
            self.prefix[i] = super().layer(i)
        return self.prefix[i]


def check_tape(tape, log, cache, count):
    """A matching text answer alone is insufficient to resume a policy gradient."""
    if (
        log["codes"] != tape.codes
        or log["lengths"] != tape.lengths.tolist()
        or log["probabilities"] != tape.probabilities.tolist()
    ):
        raise ValueError("Different autoregressive samples or conditional probabilities")
    replay = onpolicy.compact(tape, count)
    if cache.keys() != replay.keys() or any(
        cache[k].dtype != v.dtype or not torch.equal(v, cache[k]) for k, v in replay.items()
    ):
        raise ValueError("Changed hidden states in resident mode")


def first_round(folder, anchor, net, codec, check):
    """Recompute the recorded first turn and all its frozen states without writing anything."""
    contest.train(folder, anchor, limit=1)
    tester, _, parents = contest.begin()
    _, stresses, _, _ = contest.challenge(tester, parents, 0)
    trial = folder / "round-000"
    start = digest(folder / "origin.json")
    games = contest.launches(trial / "opening.json.gz", start, parents, stresses, None)
    prompts = [program.describe(b, s, r) for b, s, r in zip(parents, stresses, games, strict=True)]
    cfg = contest.cfg()
    tape = generate.generate(
        net,
        codec,
        check,
        prompts,
        ["live"] * len(prompts),
        {"live": load_file(anchor)},
        draws=cfg["children"],
        seed=cfg["seed"],
        step=0,
        temperature=cfg["temperature"],
        log=True,
    )
    check_tape(
        tape,
        league.restore(trial / "proposal.json.gz"),
        load_file(trial / "actions.safetensors"),
        cfg["children"],
    )
    print("Identical samples, activations and probabilities", len(tape.codes), flush=True)
