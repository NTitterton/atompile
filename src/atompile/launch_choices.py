"""Decode a repair from measured information on the starting drawing alone."""

from __future__ import annotations

import numpy as np

from . import launch_repair as game
from . import pattern_choices as raw

a = raw.a
N = game.NEW + game.DEMO
SEEDS = a.game.SEEDS
DESIGNERS = a.DESIGNERS
TESTERS = a.TESTERS
PLAYERS = DESIGNERS + TESTERS
SINGLE = (*DESIGNERS, "ensemble", "table")
ARM = ("supervised", "direct", "league")


def batch(panel):
    words = panel["test"] + panel["example"]
    if len(words) != N or len(set(words)) != len(words):
        raise ValueError("Unexpected held-out and example requests")
    return words


def difference(z, b):
    with np.errstate(over="ignore", invalid="ignore"):
        val = np.subtract(z, b, dtype=np.float32)
    if not np.isfinite(val).all():
        raise ValueError("Nonfinite policy")
    return val


def inputs(words):
    if not 0 < len(words) <= N:
        raise ValueError("Unexpected number of requests")
    cols = []
    for word in words:
        game.screen.number(word)
        cols.append([k for k in range(64) if k % 4 != int(word[k // 4])])
    return np.asarray(cols, dtype=np.int64)


def decode(words, data):
    """Read the raw base policy and the change in each adapted logit."""
    if set(data) != set(PLAYERS):
        raise ValueError("Incomplete repair policies")
    cols = inputs(words)
    z = {k: raw.values(k, data[k], len(words)) for k in PLAYERS}
    frozen = z["base"]
    actions = {}
    testers = {}
    ties = {}
    logp = {}
    for who in PLAYERS:
        if who in TESTERS:
            scores = difference(z[who], frozen[:, 64:])
            out = testers
        else:
            vals = z[who][:, :64]
            if who != "base":
                vals = difference(vals, frozen[:, :64])
            scores = np.take_along_axis(vals, cols, axis=1)
            out = actions
        logp[who] = a.logp(scores)
        out[who] = scores.argmax(1).tolist()
        ties[who] = int(((scores == scores.max(1, keepdims=True)).sum(1) > 1).sum())
    pool = np.stack([logp[a.label(seed, "league")] for seed in SEEDS]).mean(0)
    actions["ensemble"] = pool.argmax(1).tolist()
    ties["ensemble"] = int(((pool == pool.max(1, keepdims=True)).sum(1) > 1).sum())
    return dict(
        moves=actions, conditions=testers, ties=ties, logits=sum(row.size for row in z.values())
    ), logp


def propose(panel, training, data):
    words = batch(panel)
    picks, logp = decode(words, data)
    moves = picks["moves"]
    moves["table"] = [game.suggest(training["table"], x) for x in words]
    edited = {
        k: [game.edits(w)[1 + j] for w, j in zip(words, line, strict=True)]
        for k, line in moves.items()
    }
    if set(moves) != set(SINGLE) or any(
        w == u for edits in edited.values() for w, u in zip(words, edits, strict=True)
    ):
        raise ValueError("Invalid repair")
    return dict(**picks, edited=edited), logp


def verify(note, panel, training, raw_scores):
    picks, logp = propose(panel, training, raw_scores)
    if (
        note["version"] != "launch-picks-1"
        or note["plan"] != training["plan"]
        or note["rules"] != training["rules"]
        or note["questions"] != N
        or note["payload"] != game.stamp(raw_scores)
        or game.stamp(picks) != game.stamp(note["picks"])
    ):
        raise ValueError("Changed inputs, scores, proposals or control")
    return logp
