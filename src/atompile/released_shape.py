"""Compare releases in finished atom order without fitting a best rotation."""

from __future__ import annotations

import base64
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from . import gear_states, tooth_recipe

CONFIG = Path("configs/released-shape.json")
PIN = "f596d41e2f7030e88cd86a2913bebc7a1acac3174d49bcb294b8aec2dcdbad27"


def plan(path=CONFIG):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
        raise ValueError("Expected the original release comparison")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Different release comparison")
    return json.loads(raw)


def unpack(text, length):
    if type(text) is not str or len(text) != 4 * ((length + 2) // 3):
        raise ValueError("Wrong encoded length")
    data = base64.b64decode(text, validate=True)
    if len(data) != length or base64.b64encode(data).decode() != text:
        raise ValueError("Noncanonical array")
    return data


def drawing(source, cfg):
    """The three arrays specify local order, units of Å and zero-based bond indices."""
    n = cfg["atoms"]
    if set(source) != {"numbers", "xyz", "bonds"}:
        raise ValueError("Unexpected drawing fields")
    z = np.frombuffer(unpack(source["numbers"], n), dtype="u1")
    xyz = np.frombuffer(unpack(source["xyz"], n * 24), dtype="<f8").reshape(n, 3)
    degrees = np.where(z == 6, 4, 1).sum()
    edges = np.frombuffer(unpack(source["bonds"], int(2 * degrees)), dtype="<u2").reshape(-1, 2)
    part = tooth_recipe.Structure(z, xyz, edges)
    if part.signature() != cfg["drawing"]:
        raise ValueError("Unexpected follower or atom order")
    return part


def labels(cfg):
    return [*cfg["misses"], *cfg["controls"]]


def expected(cfg, old):
    """Trust only digests in the earlier, separately pinned calculation."""
    names = labels(cfg)
    hashes = {}
    for name in names:
        pace, tag = name.split(".")
        entry = old[cfg["gear"] + "-" + pace]
        trial = entry["directions"][tag]
        if entry["wheel"] != cfg["gear"] or entry["pace"] != pace or trial["release"] is None:
            raise ValueError("Unresolved loading or missing release")
        zero = entry["zero"]["record"]["state_sha256"]
        if hashes.setdefault("zero", zero) != zero:
            raise ValueError("Changed reference")
        final = trial["points"][-1]
        if final["load"] != (1070 if tag.endswith("+") else -1070):
            raise ValueError("Missing full load")
        hashes[name + ".on"] = final["entry"]["record"]["state_sha256"]
        hashes[name] = trial["release"]["record"]["state_sha256"]
    return hashes


def decode(payload, cfg, hashes):
    if set(payload) != {"drawing", "states"} or set(payload["states"]) != set(hashes):
        raise ValueError("Different trajectory inventory")
    part = drawing(payload["drawing"], cfg)
    n = len(part.numbers)
    states = {
        k: gear_states.array(n, unpack(payload["states"][k], 48 * n), sha)
        for k, sha in hashes.items()
    }
    hub = (part.numbers == 6) & (np.hypot(part.xyz[:, 0], part.xyz[:, 1]) <= 10.0)
    if not hub.any() or any(not np.array_equal(v[hub, :3], part.xyz[hub]) for v in states.values()):
        raise ValueError("Moved or missing hub")
    return part, states


def distances(first, second):
    if (
        first.shape != second.shape
        or first.ndim != 2
        or first.shape[1] != 3
        or not len(first)
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("Need matched Cartesian coordinates")
    return np.linalg.norm(first - second, axis=1)


def compare(cfg, xyz):
    """All pairwise distances matter. Agreement with one anchor can be misleading."""
    names = labels(cfg)
    if set(xyz) != {"zero", *names}:
        raise ValueError("Missing release coordinates")
    miss = cfg["misses"]
    limit = cfg["same_A"]

    def peak(a, b):
        return float(distances(xyz[a], xyz[b]).max())

    comparisons = {k: {q: peak(k, q) for q in names[j + 1 :]} for j, k in enumerate(names[:-1])}
    same = max(comparisons[a][b] for a, b in itertools.combinations(miss, 2))
    control = max(peak(k, "zero") for k in cfg["controls"])
    gap = min(peak(k, "zero") for k in miss)
    return dict(
        maximum_A=comparisons,
        within_misses_A=same,
        control_to_zero_A=control,
        closest_miss_to_zero_A=gap,
        shared=bool(max(same, control) <= limit < gap),
    )


def connected(edges, mask):
    """Sizes of bonded components in the induced graph of displaced atoms."""
    neighbors = {int(i): [] for i in np.flatnonzero(mask)}
    for a, b in edges[mask[edges].all(axis=1)]:
        neighbors[int(a)].append(int(b))
        neighbors[int(b)].append(int(a))
    sizes = []
    while neighbors:
        todo = [next(iter(neighbors))]
        size = 0
        while todo:
            index = todo.pop()
            if index in neighbors:
                size += 1
                todo.extend(neighbors.pop(index))
        sizes.append(size)
    return sorted(sizes, reverse=True)


def describe(part, origin, x, thresholds):
    z = part.numbers
    shifts = distances(origin, x)
    edges = part.bonds.astype(np.int64)
    i, j = edges.T
    lengths = distances(origin[i], origin[j])
    changed = distances(x[i], x[j]) - lengths

    def site(k):
        return dict(
            index=int(k),
            element=int(z[k]),
            shift_A=float(shifts[k]),
            from_A=origin[k].tolist(),
            to_A=x[k].tolist(),
        )

    def species(number):
        which = z == number
        return site(int(np.argmax(np.where(which, shifts, -1))))

    def component(cut):
        mask = shifts >= cut
        return dict(
            at_least_A=cut,
            carbon=int((mask & (z == 6)).sum()),
            hydrogen=int((mask & (z == 1)).sum()),
            components=connected(edges, mask),
        )

    largest = int(np.argmax(abs(changed)))
    return dict(
        max_A=float(shifts.max()),
        rms_A=float(np.mean(shifts**2) ** 0.5),
        carbon=species(6),
        hydrogen=species(1),
        groups=[component(t) for t in thresholds],
        bond=dict(
            ends=edges[largest].tolist(),
            before_A=float(lengths[largest]),
            delta_A=float(changed[largest]),
        ),
    )


def grade(cfg, payload, old):
    hashes = expected(cfg, old)
    part, states = decode(payload, cfg, hashes)
    xyz = {k: x[:, :3] for k, x in states.items()}
    results = compare(cfg, {k: xyz[k] for k in ["zero", *labels(cfg)]})
    details = {k: describe(part, xyz["zero"], xyz[k], cfg["shifts_A"]) for k in xyz if k != "zero"}
    return dict(states=hashes, comparison=results, profiles=details)
