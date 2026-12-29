"""Decode a Sectors designer choice in prompt order and in physical order."""

from __future__ import annotations

import numpy as np

from atompile import sector_results as results
from atompile import sectors as game
from nanollm.posttrain import backbone

from . import blocks, role_io
from . import sector_fit as p
from . import shim_fit as fit


def key(policy, seed):
    if policy == "base" and seed is None:
        return "base"
    if policy not in results.LEARNED or type(seed) is not int or seed not in results.SEEDS:
        raise ValueError("Expected base without a seed or a trained designer with a seed")
    return fit.name(seed, policy)


def scores(row, width):
    z = np.asarray(row, np.float32)
    if z.shape != (width,) or not np.isfinite(z).all() or z.tolist() != row:
        raise ValueError("Expected finite float32 logits")
    return z


def describe(policy, seed, logits, mode="ordered"):
    """Return the chosen letter, physical edit and optional simultaneous tester."""
    name = key(policy, seed)
    z = scores(logits[name], 14 if policy == "base" else 6)[:6]
    k = int(z.argmax())
    physical = game.permutation(mode)[k]
    result = dict(
        policy=policy,
        seed=seed,
        letter=game.LETTERS[k],
        physical=game.LETTERS[physical],
        designer_logits=z.tolist(),
    )
    if policy == "league":
        base = scores(logits["base"], 14)[6:]
        raw = scores(logits[fit.name(seed, "tester")], 8)
        with np.errstate(over="ignore"):
            delta = raw - base
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite tester logits")
        j = int(delta.argmax())
        result["tester"] = dict(
            sector=j,
            start_degree=j * 45,
            stop_degree=(j + 1) * 45,
            logits=delta.tolist(),
            raw=raw.tolist(),
            base=base.tolist(),
        )
    return result


def recorded(observations, source, policy, seed, mode="ordered", i=0):
    """Recreate a public decision without using labels or changing the menu."""
    if type(i) is not int or not 0 <= i < len(observations):
        raise ValueError("Unknown evaluation drawing")
    data = observations[i]
    prompt = game.prompt(data, mode)
    raw = source[mode]
    logits = {k: v[i] for k, v in raw["logits"].items()}
    d = describe(policy, seed, logits, mode)
    if (
        game.LETTERS.index(d["letter"]) != raw["choices"][key(policy, seed)][i]
        or policy == "league"
        and d["tester"]["sector"] != raw["choices"][fit.name(seed, "tester")][i]
    ):
        raise ValueError("Prediction differs from the recorded choice")
    return dict(index=i, mode=mode, observation=data, prompt=prompt, decision=d)


def query(net, codec, tokens, policy, seed, weights, check, mode="ordered"):
    game.permutation(mode)
    logits = role_io.scores(net, codec, tokens, key(policy, seed), policy, seed, weights, check)
    return describe(policy, seed, logits, mode)


def predict(data, policy, seed, folder, checkpoints, *, mode="ordered", sha256=None, guard=False):
    """One new observation. Only this route requires a checkpoint and CUDA."""
    from . import sector_package as package

    key(policy, seed)
    prompt = game.prompt(data, mode)
    stamp = package.verify(folder, sha256)
    codec, tokenizer = p.common.encoder(checkpoints)
    tokens = p.enc.tokenize([prompt], codec)
    original = fit.read(folder / "training.json")["run"]["prefix"]["plan"]
    if (
        tokenizer != original["tokenizer"]
        or tokens.description["vocabulary"] != original["tokens"]["vocabulary"]
    ):
        raise ValueError("Different training tokenizer")

    def weights(s, k):
        return fit.fit.reader(role_io.weights(folder, s, k))

    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        d = query(net, codec, tokens, policy, seed, weights, check, mode)
    return dict(
        model=stamp["sha256"],
        mode=mode,
        prompt=prompt,
        inputs=tokens.description["inputs"],
        decision=d,
    )
