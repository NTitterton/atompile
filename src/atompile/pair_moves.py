"""Trial submissions from physical lookup and neural scores, without an angle table."""

from __future__ import annotations

import numpy as np

from . import pair_trial as g
from . import pattern_strategy as a

N = len(g.q.TEST)
W = g.ACTIONS
PLAYERS = (*a.DESIGNERS, *a.TESTERS)
METHODS = (*g.BASELINES, "raw", *a.DESIGNERS)


def width(name):
    if name == "base":
        return W + 8
    if name in a.DESIGNERS:
        return W
    if name in a.TESTERS:
        return 8
    raise ValueError("Unrecognized player")


def validate(raw, n):
    if not 0 < n <= N or set(raw) != set(PLAYERS):
        raise ValueError("Expected every player")
    for name, x in raw.items():
        if x.shape != (n, width(name)) or x.dtype != np.dtype("<f4") or not np.isfinite(x).all():
            raise ValueError("Expected all finite single-precision scores")


def pack(values, n=N):
    """Store float32 bits as little-endian hexadecimal, no decimal conversion."""
    validate(values, n)
    return {k: v.tobytes().hex() for k, v in values.items()}


def unpack(record, n=N):
    if not 0 < n <= N or set(record) != set(PLAYERS):
        raise ValueError("Incomplete score package")
    values = {}
    for name, row in record.items():
        if type(row) is not str or len(row) != n * width(name) * 8:
            raise ValueError("Unexpected score length")
        values[name] = np.frombuffer(bytes.fromhex(row), dtype="<f4").reshape(n, -1)
    validate(values, n)
    if pack(values, n) != record:
        raise ValueError("Unexpected score format")
    return values


def proposals(probes, blocked, library):
    """Construct the reference decisions without any signed test panels."""
    actions = {k: [] for k in g.BASELINES}
    fixed, menus = [], []
    for req, p in zip(g.q.TEST, probes, strict=True):
        if p.phases != 2:
            raise ValueError("Two-phase observations required")
        inc, controls = g.controls(req, p, blocked, library)
        fixed.append(inc)
        for k, v in controls.items():
            actions[k].append(v)
        cols = g.KNOWN + g.order(p)[1]
        menus.append((g.guess(p, blocked)[0][cols], g.catalog(p.draft)[cols]))
    return fixed, actions, menus


def scores(raw, menus):
    """Use the neutral reference from this very forward pass."""
    validate(raw, len(menus))
    src = raw["base"]
    prior = g.prior(np.stack([pred.max(1) for pred, _ in menus]), 2)
    with np.errstate(over="raise", invalid="raise"):
        design = {"raw": src[:, :W].astype(np.float64)}
        design.update({k: prior + (raw[k][:, :W] - src[:, :W]) for k in a.DESIGNERS})
        test = {k: raw[k] - src[:, W:] for k in a.TESTERS}
    return design, test


def decide(z, menus):
    answers = [g.best(row, est, words) for row, (est, words) in zip(z, menus, strict=True)]
    return answers, int(((z == z.max(1, keepdims=True)).sum(1) > 1).sum())


def decode(raw, probes, blocked, library):
    fixed, actions, menus = proposals(probes, blocked, library)
    design, loads = scores(raw, menus)
    ties = {}
    for k, z in design.items():
        actions[k], ties[k] = decide(z, menus)
    if actions["base"] != actions["additive"]:
        raise ValueError("Untouched decoder differed from the additive proposal")
    words = {
        k: [g.q.encode(m[j]) for j, (_, m) in zip(row, menus, strict=True)]
        for k, row in actions.items()
    }
    testers = {k: z.argmax(1).tolist() for k, z in loads.items()}
    picks = dict(
        incumbent=fixed,
        actions=actions,
        words=words,
        ties=ties,
        testers=testers,
        logits=sum(x.size for x in raw.values()),
    )
    return picks, {k: np.exp(a.logp(z)) for k, z in loads.items()}
