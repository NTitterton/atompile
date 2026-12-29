"""Decode an Open Exchange inventory without loading a simulation library.

A move is one pair of indices into a shuffled inventory. Its physical
order does not depend on how the endpoints are shown to the model.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter

SPEC = "686c5461fa89226613cd2f52f979dc4de8191c4a69fcec072da693ebb5dce452"
SEED = 2762017
MAX_CHAINS = 191
MAX_PAIRS = 2480
RESULTS = {
    "+": "legal",
    "T": "training exchange",
    "E": "earlier evaluation exchange",
    "D": "reserved drawing",
    "B": "imbalance",
    "C": "cap clearance",
    "F": "disconnected",
    "V": "changed valence",
    "P": "protected site",
    "U": "converging caps",
    "H": "terminal carbon",
    "I": "inverse unavailable",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def order(parent, sign, path):
    return fingerprint([SEED, parent, sign, path])


def magnitude(ppm):
    if type(ppm) is not int or not 0 <= ppm <= 1_000_000_000:
        raise ValueError("Expected a nonnegative endpoint estimate")
    return min(999, round(32 * math.log2(1 + ppm)))


def fields(chain):
    """Decoded length, angle in five-degree steps, r and z in 0.1 Å, and cost bin."""
    sign, sites, degree, radius, z, ppm = chain
    if (
        type(sign) is not int
        or sign not in (-1, 1)
        or not isinstance(sites, list)
        or not 2 <= len(sites) <= 10
        or not all(type(v) is int and 0 <= v < 65536 for v in sites)
        or sorted(set(sites)) != sites
        or type(degree) is not int
        or not 0 <= degree < 360
        or type(radius) is not int
        or not 0 <= radius <= 999
        or type(z) is not int
        or not -500 <= z < 500
    ):
        raise ValueError("Invalid chain")
    return len(sites), round(degree / 5) % 72, radius, z, magnitude(ppm)


def check(row):
    if not isinstance(row, dict) or set(row) != {"id", "parent", "chains", "pairs", "screen"}:
        raise ValueError("Unexpected inventory")
    key, table, pairs, status = row["parent"], row["chains"], row["pairs"], row["screen"]
    if (
        type(row["id"]) is not str
        or not row["id"]
        or not isinstance(key, str)
        or len(key) != 64
        or any(x not in "0123456789abcdef" for x in key)
        or not isinstance(table, list)
        or len(table) > MAX_CHAINS
        or not isinstance(pairs, list)
        or not isinstance(status, str)
        or len(status) > MAX_PAIRS
        or not set(status) <= set(RESULTS)
        or status.count("+") != len(pairs)
    ):
        raise ValueError("Broken accounting")
    keys = []
    removed = set()
    added = set()
    for ch in table:
        fields(ch)
        keys.append(order(key, ch[0], ch[1]))
        (removed if ch[0] == -1 else added).update(ch[1])
    if keys != sorted(set(keys)) or removed & added:
        raise ValueError("Chains overlap or changed order")
    used = set()
    last = None
    for pair in pairs:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(type(x) is int and 0 <= x < len(table) for x in pair)
        ):
            raise ValueError("Invalid edge indices")
        a, b = (table[x] for x in pair)
        paths = (a[1], b[1])
        if (
            a[0] != -1
            or b[0] != 1
            or len(a[1]) != len(b[1])
            or (last is not None and paths <= last)
        ):
            raise ValueError("Invalid edge or physical order")
        used.update(pair)
        last = paths
    if len(used) != len(table):
        raise ValueError("Unused chain")
    return {RESULTS[k]: v for k, v in sorted(Counter(status).items())}


def exchange(row, number):
    if type(number) is not int or not 0 <= number < len(row["pairs"]):
        raise ValueError("Expected a legal exchange")
    i, j = row["pairs"][number]
    return tuple(row["chains"][i][1]), tuple(row["chains"][j][1])


def edit(row, number, deleted):
    """Return sorted deleted carbon IDs after a legal swap on this parent."""
    remove, fill = exchange(row, number)
    current = set(deleted)
    if not current.isdisjoint(remove) or not set(fill) <= current:
        raise ValueError("Edit incompatible with drawing")
    return sorted((current - set(fill)).union(remove))
