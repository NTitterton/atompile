"""Predict one designer letter and, for self-play, one opposing tester digit."""

from __future__ import annotations

import numpy as np
import torch

from atompile import rebuild_choices as choices
from atompile import rebuild_game as game
from atompile import rebuild_results as results
from nanollm.posttrain import backbone

from . import blocks, cache
from . import rebuild_fit as players
from . import shim_fit as fit


def key(policy, seed):
    if policy not in results.MODELS or (
        seed is not None if policy == "base" else type(seed) is not int or seed not in results.SEEDS
    ):
        raise ValueError("Expected base without a seed or one fitted designer with a seed")
    return results.key(policy, seed)


def describe(policy, seed, logits):
    """Convert the restricted vocabulary scores to the action actually executed."""
    name = key(policy, seed)
    z = results.base_scores(dict(policy=policy, logits=logits[name]))
    k = int(z[:6].argmax())
    out = dict(policy=policy, seed=seed, proposal=game.MOVES[k + 1], designer_logits=z[:6].tolist())
    if policy == "league":
        base = results.base_scores(dict(policy="base", logits=logits["base"]))
        tester = results.base_scores(
            dict(policy="tester", logits=logits[results.key("tester", seed)])
        )
        delta = tester - base[6:]
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite tester logits")
        out["tester"] = dict(
            **choices.targeted(int(delta.argmax())),
            logits=delta.tolist(),
            raw=tester.tolist(),
            base=base[6:].tolist(),
        )
    return out


def recorded(observations, source, policy, seed, variant="observed", i=0):
    """Expose the launch request, observation and proposal. Never reveal a candidate outcome."""
    if variant not in players.MODES:
        raise ValueError("Unknown feedback mode")
    if type(i) is not int or not 0 <= i < len(observations):
        raise ValueError("Unknown installation")
    x, feedback = observations[i]
    game.binary(feedback, (8,))
    raw = source[variant]
    logits = {k: z[i] for k, z in raw["logits"].items()}
    decision = describe(policy, seed, logits)
    if (
        game.MOVES.index(decision["proposal"]) - 1 != raw["choices"][key(policy, seed)][i]
        or policy == "league"
        and decision["tester"]["action"] != raw["choices"][results.key("tester", seed)][i]
    ):
        raise ValueError("Prediction disagrees with the committed decision")
    bits = feedback if variant == "observed" else game.swap(feedback)
    return dict(
        id=f"screen.{i:04d}",
        variant=variant,
        feedback=bits,
        opening=game.request(x, "start"),
        prompt=game.prompt(x, bits),
        decision=decision,
        alternative=game.request(x, decision["proposal"]) if not all(bits) else None,
    )


@torch.no_grad()
def query(net, codec, tokens, policy, seed, weights, check):
    """Use the same order of operations and unit batch as the evaluation."""
    name = key(policy, seed)
    if len(tokens.ids) != 1:
        raise ValueError("Expected one request")
    hidden = cache.prefill(net, tokens.ids, check, batch=1)
    players.prefix.validate(hidden, 1)
    inputs = hidden.cuda(), tokens.lengths.cuda()
    torch.manual_seed(players.seeds()[0])
    model = fit.Player(net, codec)

    def read(role):
        check(force=True)
        if role != "base":
            model.use(weights(seed, role))
        y = model(*inputs)[0]
        section = (
            slice(None)
            if role == "base"
            else slice(6, None)
            if role == "tester"
            else slice(None, 6)
        )
        return y[section].tolist()

    logits = {}
    if policy == "league":
        logits["base"] = read("base")
        logits[results.key("tester", seed)] = read("tester")
    logits[name] = read(policy)
    return describe(policy, seed, logits)


def predict(site, feedback, policy, seed, folder, checkpoints, *, sha256=None, guard=False):
    """Single observation. This path is opt-in and requires a pinned CUDA environment."""
    from . import rebuild_package as package

    key(policy, seed)
    stamp = package.verify(folder, sha256)
    codec, tokenizer = players.encoder(checkpoints)
    tokens = players.tokenize([(site, feedback)], codec)
    info = fit.read(folder / "training.json")["run"]["prefix"]
    if (
        tokenizer != info["plan"]["tokenizer"]
        or tokens.description["vocabulary"] != info["plan"]["tokens"]["vocabulary"]
    ):
        raise ValueError("Expected the trained vocabulary and tokenizer")

    def weights(s, k):
        return fit.fit.reader(package.weights(folder, s, k))

    with blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check:
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        decision = query(net, codec, tokens, policy, seed, weights, check)
    return dict(model=stamp["sha256"], inputs=tokens.description["inputs"], **decision)
