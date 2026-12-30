"""Decode twelve proposals from public single edits and blind logits."""

from __future__ import annotations

import hashlib

import numpy as np

from . import best_reply as rule
from . import feedback_moves as ref

g, N, W = ref.g, ref.N, rule.N
MODES, SEEDS, ROLES = rule.MODES, rule.SEEDS, rule.ROLES


def key(mode, seed, role):
    if mode not in MODES or seed not in SEEDS or role not in ROLES:
        raise ValueError("Unknown best reply designer")
    return f"{mode}/{role}-{seed}"


def anchor(mode, seed):
    return ref.key(mode, mode, ref.a.label(seed, "supervised"))


DESIGNERS = tuple(key(m, s, r) for m in MODES for s in SEEDS for r in ROLES)


def references(mode):
    return ["base", *(anchor(mode, s) for s in SEEDS)]


def columns(mode):
    return {
        "base": W + 8,
        **{anchor(mode, s): W for s in SEEDS},
        **{key(mode, s, r): W for s in SEEDS for r in ROLES},
    }


def signature(values, mode, n=N):
    cols = columns(mode)
    if type(n) is not int or not 1 <= n <= N or set(values) != set(cols):
        raise ValueError("Need all ten arrays for this presentation")
    result = {}
    for k, width in cols.items():
        x = values[k]
        if x.dtype != np.dtype("<f4") or x.shape != (n, width) or not np.isfinite(x).all():
            raise ValueError("Wrong logits")
        result[k] = hashlib.sha256(x.tobytes()).hexdigest()
    return result


def compare(scores, earlier):
    if set(scores) != set(MODES) or any(
        set(scores[m]) != set(columns(m))
        or any(
            type(x) is not str or len(x) != 64 or bytes.fromhex(x).hex() != x
            for x in scores[m].values()
        )
        or any(scores[m][k] != earlier["scores"][m][k] for k in references(m))
        for m in MODES
    ):
        raise ValueError("Changed base or supervised score arrays")


def menus_of(probes):
    if any(obs.phases != 2 for obs in probes):
        raise ValueError("Need both angular offsets")
    menus = []
    for obs in probes:
        ix = g.KNOWN + g.order(obs)[1]
        words = g.catalog(obs.draft)[ix]
        menus.append(words)
    return menus


def validated(picks, earlier, n=N):
    if (
        type(n) is not int
        or not 1 <= n <= N
        or picks["logits"] != n * sum(sum(columns(v).values()) for v in MODES)
        or any(set(picks[k]) != set(DESIGNERS) for k in ("actions", "ties", "words"))
        or any(type(x) is not int or not 0 <= x <= n for x in picks["ties"].values())
        or any(
            len(row) != n or any(type(x) is not int or not 0 <= x < W for x in row)
            for row in picks["actions"].values()
        )
        or any(
            len(row) != n
            or any(type(x) is not str or len(x) != 16 or not set(x) <= set("0123") for x in row)
            for row in picks["words"].values()
        )
    ):
        raise ValueError("Incomplete best reply submission")
    compare(picks["scores"], earlier)


def verify(picks, earlier, probes):
    validated(picks, earlier, len(probes))
    words = menus_of(probes)
    for k, row in picks["actions"].items():
        if [g.q.encode(w[i]) for w, i in zip(words, row, strict=True)] != picks["words"][k]:
            raise ValueError("A move and its physical drawing disagree")


def decode(values, earlier, probes, blocked, library, *, requests=ref.api.REQUESTS):
    n = len(probes)
    if set(values) != set(MODES):
        raise ValueError("Expected both prompts")
    scores = {m: signature(values[m], m, n) for m in MODES}
    compare(scores, earlier)
    fixed, controls, menus = ref.proposals(probes, blocked, library, requests=requests)
    if fixed != earlier["incumbent"] or any(
        earlier["actions"][k] != v for k, v in controls.items()
    ):
        raise ValueError("Changed controls or probes")
    prior = g.prior(np.stack([c.max(1) for c, _ in menus]), 2)
    actions, words, ties = {}, {}, {}
    for m in MODES:
        raw = values[m]
        ref_logits = raw["base"][:, :W]
        for k in columns(m):
            with np.errstate(over="raise", invalid="raise"):
                z = prior + (raw[k][:, :W] - ref_logits)
            ids, count = ref.old.decide(z, menus)
            if k in references(m):
                name = "additive" if k == "base" else k
                if ids != earlier["actions"][name] or (k != "base" and count != earlier["ties"][k]):
                    raise ValueError("Changed reference policy decision")
                continue
            actions[k], ties[k] = ids, count
            words[k] = [g.q.encode(w[i]) for (_, w), i in zip(menus, ids, strict=True)]
    result = dict(
        scores=scores,
        actions=actions,
        words=words,
        ties=ties,
        logits=sum(x.size for row in values.values() for x in row.values()),
    )
    verify(result, earlier, probes)
    return result
