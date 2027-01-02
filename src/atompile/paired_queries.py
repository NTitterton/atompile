"""Lossless digit scores for two ordered traversals of a fixed set of prompts."""

from __future__ import annotations

import base64
import math

import numpy as np

from . import brake_players as p

d = p.d
WIDTH = p.COLS * 2
BLOCK = 3_100_000
LIMIT = 8_000_000


def sequence(n, reverse):
    if type(n) is not int or not 1 <= n <= 12 or type(reverse) is not bool:
        raise ValueError("Wrong number of prompt groups")
    return list(range(n))[::-1] if reverse else list(range(n))


def offsets(n, reverse):
    if type(n) is not int or not p.GROUP <= n <= 384 or n % p.GROUP or type(reverse) is not bool:
        raise ValueError("Expected complete batches of 16")
    ids = list(range(0, n, p.GROUP))
    return ids[::-1] if reverse else ids


def order(players, reverse):
    if (
        not players
        or players[0] != "base"
        or any(type(k) is not str or not k for k in players)
        or len(set(players)) != len(players)
    ):
        raise ValueError("Distinct named players required")
    return list(reversed(players)) if reverse else list(players)


def pack(scores, players, n):
    offsets(n, False)
    if set(scores) != set(order(players, False)):
        raise ValueError("Need every player exactly once")
    raw = {}
    for name, z in scores.items():
        if (
            not isinstance(z, np.ndarray)
            or z.dtype != np.float32
            or z.shape != (n, WIDTH)
            or not np.isfinite(z).all()
        ):
            raise ValueError("Unexpected score tensor")
        raw[name] = base64.b64encode(z.astype("<f4").tobytes()).decode("ascii")
    if len(d.encode(raw)) > BLOCK:
        raise ValueError("Too many candidates")
    return raw


def unpack(raw, players, n):
    offsets(n, False)
    if set(raw) != set(order(players, False)) or any(
        type(v) is not str or len(v) != 4 * ((4 * n * WIDTH + 2) // 3) for v in raw.values()
    ):
        raise ValueError("Missing or oversized score block")
    values = {
        k: np.frombuffer(base64.b64decode(v, validate=True), "<f4").reshape(n, WIDTH)
        for k, v in raw.items()
    }
    if pack(values, players, n) != raw:
        raise ValueError("Noncanonical readout")
    return values


def validate(job, index, reverse, raw, ticket, players, group):
    n = group["tokens"]["rows"]
    if (
        type(ticket.get("index")) is not int
        or ticket["index"] != index
        or ticket["job"] != d.stamp(job)
        or ticket["reverse"] is not reverse
        or ticket["players"] != order(players, reverse)
        or ticket["batches"] != offsets(n, reverse)
        or ticket["scores"] != d.stamp(raw)
        or d.encode(ticket["prefix"]["plan"]) != d.encode(group)
        or not d.fingerprint(ticket["prefix"]["sha256"])
        or not math.isfinite(ticket["seconds"])
        or ticket["seconds"] <= 0
    ):
        raise ValueError("Different group, order or input identities")
    return unpack(raw, players, n)


def verify(job, groups, players, raw, checks):
    ids = sequence(len(groups), False)
    names = {str(i) for i in ids}
    if (
        set(raw) != names
        or set(checks) != {"forward", "reverse"}
        or any(set(run) != names for run in checks.values())
    ):
        raise ValueError("Two complete traversals required")
    rows = {k: [] for k in players}
    for i in ids:
        key = str(i)
        left, right = (checks[phase][key] for phase in ("forward", "reverse"))
        scores = validate(job, i, False, raw[key], left, players, groups[i])
        validate(job, i, True, raw[key], right, players, groups[i])
        if left["prefix"]["sha256"] != right["prefix"]["sha256"]:
            raise ValueError("Different hidden activations")
        for name in rows:
            rows[name].append(scores[name])
    return {k: np.concatenate(v) for k, v in rows.items()}
