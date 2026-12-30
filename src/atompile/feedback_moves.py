"""Blind decisions for matched and crossed Load Feedback prompts.

Only the prompt, submitted scores and training references enter this module.
Keep every learned action and a compact copy of the tester logits alongside
digests for the full arrays in the model release.
"""

from __future__ import annotations

import hashlib

import numpy as np

from . import load_feedback as api
from . import pair_moves as old

a, g, N = old.a, old.g, api.QUESTIONS
VIEWS = ("plain", "informed")
CROSSES = tuple((w, p) for w in VIEWS for p in VIEWS)
RAW = tuple("raw/" + p for p in VIEWS)


def key(weights, prompt, name):
    if (weights, prompt) not in CROSSES or name not in old.PLAYERS or name == "base":
        raise ValueError("Expected a named designer or tester")
    return "/".join((weights, prompt, name))


def named(players):
    return tuple(key(w, p, k) for w, p in CROSSES for k in players if k != "base")


TESTERS = named(a.TESTERS)
DESIGNERS = named(a.DESIGNERS)
METHODS = (*g.BASELINES, *RAW, *DESIGNERS)


def columns(prompt):
    if prompt not in VIEWS:
        raise ValueError("Unknown presentation")
    return {
        "base": g.ACTIONS + 8,
        **{key(w, prompt, k): old.width(k) for w in VIEWS for k in old.PLAYERS if k != "base"},
    }


def signature(values, prompt, n=N):
    sizes = columns(prompt)
    if type(n) is not int or not 1 <= n <= N or set(sizes) != set(values):
        raise ValueError("Expected all 25 score arrays")
    out = {}
    for k, width in sizes.items():
        x = values[k]
        if x.shape != (n, width) or x.dtype != np.dtype("<f4") or not np.isfinite(x).all():
            raise ValueError("Invalid score array")
        out[k] = hashlib.sha256(x.tobytes()).hexdigest()
    return out


def proposals(probes, blocked, library, *, requests=api.REQUESTS):
    """Choose all non-neural references before looking at any trial."""
    if not 1 <= len(requests) <= N or len(requests) != len(probes):
        raise ValueError("Need observations in request order")
    fixed, menus = [], []
    picks = {k: [] for k in g.BASELINES}
    for req, obs in zip(requests, probes, strict=True):
        if obs.phases != 2:
            raise ValueError("Expected both angular offsets")
        start, controls = g.controls(req, obs, blocked, library)
        fixed.append(start)
        for k in g.BASELINES:
            picks[k].append(controls[k])
        ix = g.KNOWN + g.order(obs)[1]
        menus.append((g.guess(obs, blocked)[0][ix], g.catalog(obs.draft)[ix]))
    return fixed, picks, menus


def unpack_testers(data, n=N):
    if type(n) is not int or not 1 <= n <= N or set(data) != set(TESTERS):
        raise ValueError("Expected all testers")
    result = {}
    for name, x in data.items():
        if type(x) is not str or len(x) != n * 8 * 8:
            raise ValueError("Wrong tester score length")
        raw = bytes.fromhex(x)
        v = np.frombuffer(raw, dtype="<f4")
        if raw.hex() != x or not np.isfinite(v).all():
            raise ValueError("Unexpected tester logits")
        result[name] = v.reshape(n, 8)
    return result


def group(values, weights, prompt, span):
    return {
        k: values["base" if k == "base" else key(weights, prompt, k)][span] for k in old.PLAYERS
    }


def decode(values, probes, blocked, library, *, requests=api.REQUESTS):
    n = len(requests)
    if set(values) != set(VIEWS):
        raise ValueError("Expected both presentations")
    signatures = {p: signature(values[p], p, n) for p in VIEWS}
    fixed, actions, menus = proposals(probes, blocked, library, requests=requests)
    ties, testers, packed = {}, {}, {}
    for w, p in CROSSES:
        # Keep the published Pair Trial decoder and its 480-example limit.
        for start in range(0, n, old.N):
            s = slice(start, min(start + old.N, n))
            raw = group(values[p], w, p, s)
            design, attack = old.scores(raw, menus[s])
            for name, x in design.items():
                if name == "raw" and w != VIEWS[0]:
                    continue
                codes, count = old.decide(x, menus[s])
                if name == "base":
                    if codes != actions["additive"][s]:
                        raise ValueError("Unmodified policy does not recover additive")
                    continue
                k = "raw/" + p if name == "raw" else key(w, p, name)
                actions.setdefault(k, []).extend(codes)
                ties[k] = ties.get(k, 0) + count
            for name, x in attack.items():
                k = key(w, p, name)
                packed[k] = packed.get(k, "") + x.astype("<f4", copy=False).tobytes().hex()
                testers.setdefault(k, []).extend(x.argmax(1).tolist())
    words = {
        k: [g.q.encode(menu[i]) for i, (_, menu) in zip(row, menus, strict=True)]
        for k, row in actions.items()
    }
    result = dict(
        incumbent=fixed,
        actions=actions,
        words=words,
        testers=testers,
        scores=signatures,
        tester_residuals=packed,
        ties=ties,
        logits=sum(v.size for subset in values.values() for v in subset.values()),
    )
    validated(result, n)
    return result


def validated(picks, n=N):
    """Check compact submissions without needing the device or trial outcomes."""
    actual = picks["scores"]
    if (
        set(actual) != set(VIEWS)
        or any(set(actual[p]) != set(columns(p)) for p in VIEWS)
        or any(
            type(x) is not str or len(x) != 64 or bytes.fromhex(x).hex() != x
            for p in VIEWS
            for x in actual[p].values()
        )
        or picks["logits"] != n * sum(sum(columns(p).values()) for p in VIEWS)
        or set(picks["testers"]) != set(TESTERS)
        or set(picks["actions"]) != set(METHODS)
        or set(picks["words"]) != set(METHODS)
        or set(picks["ties"]) != set((*RAW, *DESIGNERS))
        or any(type(v) is not int or not 0 <= v <= n for v in picks["ties"].values())
    ):
        raise ValueError("Incomplete or inconsistent choices")
    for k, rows, limit in [
        ("incumbent", [picks["incumbent"]], g.KNOWN),
        ("action", picks["actions"].values(), g.ACTIONS),
        ("tester", picks["testers"].values(), 8),
    ]:
        if any(
            len(row) != n or any(type(x) is not int or not 0 <= x < limit for x in row)
            for row in rows
        ):
            raise ValueError("Invalid " + k)
    for row in picks["words"].values():
        if len(row) != n or any(
            type(x) is not str or len(x) != 16 or not set(x) <= set("0123") for x in row
        ):
            raise ValueError("Malformed proposal")
    logits = unpack_testers(picks["tester_residuals"], n)
    if any(x.argmax(1).tolist() != picks["testers"][k] for k, x in logits.items()):
        raise ValueError("Inconsistent tester scores")
    return {k: np.exp(a.logp(x)) for k, x in logits.items()}


def verify(picks, probes, blocked, library, *, requests=api.REQUESTS):
    probs = validated(picks, len(requests))
    fixed, actions, menus = proposals(probes, blocked, library, requests=requests)
    if fixed != picks["incumbent"] or any(actions[k] != picks["actions"][k] for k in actions):
        raise ValueError("Changed controls")
    for name, codes in picks["actions"].items():
        drawings = [g.q.encode(seq[j]) for j, (_, seq) in zip(codes, menus, strict=True)]
        if drawings != picks["words"][name]:
            raise ValueError("The drawing must match the chosen pair")
    return probs
