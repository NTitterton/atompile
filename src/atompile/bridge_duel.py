"""Compare small menus using pair contacts alone. No geometry or force verdicts."""

from __future__ import annotations

import numpy as np

from . import bridge_drawings as m

b, p, s, c = m.b, m.game, m.s, m.readout
LIMIT = 128
CONTEXTS = c.SIZES
POLICIES = ("native", *p.STAGES)


def request(f, data):
    if type(data) is not dict or set(data) != {"level", "programs"}:
        raise ValueError("Supply level and programs")
    k, rows = data["level"], data["programs"]
    m.split(k)
    if (
        type(rows) is not list
        or not 1 <= len(rows) <= LIMIT
        or not all(type(v) is list for v in rows)
    ):
        raise ValueError("Expected one to 128 eight-path arrays")
    codes = [b.ids(f, k, v) for v in rows]
    if len(set(codes)) != len(codes):
        raise ValueError("Duplicate program")
    return np.array(codes, dtype=np.uint8)


def example(note, level=24):
    """The lexicographically first four programs, independent of inspection results."""
    m.split(level)
    rows = []
    for block in b.blocks(note["features"], level):
        rows.extend(b.action(v.tolist()) for v in block[: 4 - len(rows)])
        if len(rows) == 4:
            return dict(level=level, programs=rows)
    raise ValueError("Not enough programs")


def required(policy, seed):
    if (
        policy not in POLICIES
        or seed is not None
        and (policy == "native" or type(seed) is not int or seed not in p.SEEDS)
    ):
        raise ValueError("Use native or a training phase with an optional registered seed")
    seeds = () if policy == "native" else p.SEEDS if seed is None else (seed,)
    return ("base", *(f"{role}-{policy}-{i}" for i in seeds for role in p.ROLES))


def contexts(note, menu):
    f = note["features"]
    codes = request(f, menu)
    index = p.terms(p.pair_map(f), codes)
    return codes, index, np.unique(index)


def batches(ids):
    """Retain original 16-row batches even when only one interaction is used."""
    if (
        ids.ndim != 1
        or ids.dtype.kind != "i"
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= p.ACTIVE
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError("Expected ordered active marker IDs")
    return [slice(int(j) * p.BATCH, (int(j) + 1) * p.BATCH) for j in np.unique(ids // p.BATCH)]


def select(index, ids, raw, policy, seed):
    """Same reduction order as the registered ranker with no unused contexts."""
    keys = required(policy, seed)
    if set(keys) != set(raw) or any(
        v.shape != (len(ids), p.WIDTH) or v.dtype != np.float32 or not np.isfinite(v).all()
        for v in raw.values()
    ):
        raise ValueError("Different model menu or missing marker values")
    if index.shape[1:] != (p.NEW,) or not np.array_equal(ids, np.unique(index)):
        raise ValueError("Unexpected interactions")
    rel = np.searchsorted(ids, index)
    z = raw["base"].astype(np.float64)
    if policy == "native":
        table = np.column_stack((z[:, 0] - z[:, 1], z[:, 2:]))
    else:
        stream = []
        for design, attack in zip(keys[1::2], keys[2::2], strict=True):
            combined = np.column_stack((raw[design][:, :2], raw[attack][:, 2:]))
            delta = combined.astype(np.float64) - z
            scores = np.column_stack((delta[:, 0] - delta[:, 1], delta[:, 2:]))
            stream.append(2.0 * np.tanh(scores / 2.0))
        table = np.mean(stream, axis=0)
    return table[rel].mean(axis=1)


def choose(note, menu, policy, seed, raw):
    """High score wins. Ties go to the first program in the catalogue."""
    codes, index, ids = contexts(note, menu)
    adjustment = select(index, ids, raw, policy, seed)
    f = note["features"]
    _, pair = b.factors(b.arrays(note), f, codes)
    prior = pair.clip(p.MINIMUM, -p.MINIMUM)
    scores = adjustment[:, 0].copy()
    axes = adjustment[:, 1:].copy()
    if policy != "native":
        scores += prior.min(1) / (p.UNIT * p.TEMP)
        axes -= prior / (p.UNIT * p.TEMP)
    values = s.rounded(scores * p.UNIT)
    ordered = sorted(range(len(codes)), key=lambda i: (-int(values[i]), menu["programs"][i]))
    return dict(
        request=menu,
        policy=policy,
        seed=seed,
        interactions=len(ids),
        choice=ordered[0],
        order=ordered,
        scores=values.tolist(),
        weak_axes=[b.AXES[j] for j in axes.argmax(1)],
        pair_margins=pair.tolist(),
    )


def recorded(note, menu, policy, seed, tables):
    _, _, ids = contexts(note, menu)
    raw = {k: tables[k][ids] for k in required(policy, seed)}
    return choose(note, menu, policy, seed, raw)
