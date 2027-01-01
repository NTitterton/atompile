"""Two simultaneous restorations on the same gear. No equilibrium solves here."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from . import restored_paths as rf
from .fetch import digest

PIN = "52487a5e0acfa4296f8029affe2bd96bcd06d1b725c10914d207cd0867f8d410"
CONFIG = Path("configs/two-bridges.json")
INTERACTIONS = Path("reports/bridge-interactions.json")
SOURCE = "4fc419594e607c0be7b8f9a5250182ea99a03b61cf5336b9871bd5a1c14e97c4"
N = 97
SPLIT = 20
LEVELS = (16, 20, 24)
SIZES = {16: 100043, 20: 551946, 24: 1772033}
MASSES = {16: 122094239, 20: 122046195, 24: 121998151}
LAYOUTS = {16: 842, 20: 5605, 24: 16097}
SCALE = 10**8
PAIRS = 4612
COUNT = PAIRS + N
LIMIT = 5_000_000
AXES = ("04", "15", "26", "37")
stamp, encode, read = rf.stamp, rf.encode, rf.read


def config():
    v = read(CONFIG, PIN, 48000)
    levels = [
        dict(
            carbon=k,
            hydrogen=8,
            cc_bonds=2 * k - 4,
            mass_mDa=MASSES[k],
            cut_patterns=LAYOUTS[k],
            proposals=SIZES[k],
        )
        for k in LEVELS
    ]
    if (
        v["version"] != "two-bridges-1"
        or v["features_sha256"] != SOURCE
        or v["axes"] != list(AXES)
        or v["parent"] != rf.cut.START
        or v["parent_mass_mDa"] != rf.cut.MASS
        or v["removed"] != 6
        or v["added"] != 2
        or v["response_scale"] != SCALE
        or v["levels"] != levels
        or v["chains"] != N
        or v["pairs"] != PAIRS
        or v["torque_pN_nm"] != rf.cut.TORQUE
        or v["ratio_limits"] != [0.25, 4]
        or v["engine"] != rf.config()["engine"]
    ):
        raise ValueError("Changed two-restoration study")
    for name, pin in v["sources"].items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or digest(path) != pin:
            raise ValueError("Changed upstream source " + name)
    return v


def forbidden(f):
    """The 77 restoration sites are mutually disjoint and nonadjacent."""
    if stamp(f) != SOURCE:
        raise ValueError("Unknown chain bank")
    pairs = {tuple(pair) for pair in f["conflicts"]}
    pairs.update((i, j + SPLIT) for i, j in f["touches"])
    if len(pairs) != 44 or any(not 0 <= i < j < N for i, j in pairs):
        raise ValueError("Different pair constraints")
    return pairs


def experiments(f):
    skip = forbidden(f)
    keys = [(i,) for i in range(N)]
    keys.extend(key for key in combinations(range(N), 2) if key not in skip)
    if len(keys) != COUNT:
        raise ValueError("Unexpected number of measurements")
    return keys


def blocks(f, level):
    """Stream in lexicographic order. Internal IDs 20 through 96 mean restorations."""
    if level not in SIZES or type(level) is not int:
        raise ValueError("Unknown carbon budget")
    skip = forbidden(f)
    n = [len(t[1]) for t in f["chains"]]
    additions = defaultdict(list)
    for i, j in combinations(range(SPLIT, N), 2):
        additions[n[i] + n[j]].append((i, j))
    clash = [0] * SPLIT
    for i, j in skip:
        if j >= SPLIT:
            clash[i] |= 1 << j
    cache = {}
    count = completed = 0
    for cuts in combinations(range(SPLIT), 6):
        if not skip.isdisjoint(combinations(cuts, 2)):
            continue
        target = sum(n[i] for i in cuts) - level
        if target not in additions:
            continue
        mask = 0
        for k in cuts:
            mask |= clash[k]
        key = target, mask
        if key not in cache:
            cache[key] = np.asarray(
                [(i, j) for i, j in additions[target] if not mask & (1 << i | 1 << j)], np.uint8
            ).reshape(-1, 2)
        pairs = cache[key]
        if len(pairs):
            block = np.empty((len(pairs), 8), np.uint8)
            block[:, :6] = cuts
            block[:, 6:] = pairs
            count += len(pairs)
            completed += 1
            yield block
    if count != SIZES[level] or completed != LAYOUTS[level]:
        raise ValueError("Changed two-path candidate list")


def matrix(f, level):
    n = SIZES[level]
    a = np.empty((n, 8), np.uint8)
    offset = 0
    for block in blocks(f, level):
        a[offset : offset + len(block)] = block
        offset += len(block)
    if offset != n:
        raise ValueError("Incomplete enumeration")
    a.flags.writeable = False
    return a


def catalog(f):
    result = {}
    for level in LEVELS:
        marker = hashlib.sha256()
        for block in blocks(f, level):
            marker.update(block.tobytes())
        result[str(level)] = dict(
            sha256=marker.hexdigest(), count=SIZES[level], cut_patterns=LAYOUTS[level]
        )
    return result


def action(ids):
    """Use two local restoration numbers when exporting a drawing."""
    if (
        len(ids) != 8
        or any(type(i) is not int for i in ids)
        or list(ids) != sorted(set(ids))
        or not (0 <= ids[0] <= ids[5] < SPLIT <= ids[6] < ids[7] < N)
    ):
        raise ValueError("Expected six cuts and two restorations")
    return list(ids[:6]) + [j - SPLIT for j in ids[6:]]


def ids(f, level, paths):
    if len(paths) != 8 or any(type(i) is not int for i in paths):
        raise ValueError("Invalid move")
    v = tuple(paths[:6]) + tuple(i + SPLIT for i in paths[6:])
    if (
        level not in LEVELS
        or type(level) is not int
        or action(v) != list(paths)
        or not forbidden(f).isdisjoint(combinations(v, 2))
        or -sum(f["chains"][j][0] * len(f["chains"][j][1]) for j in v) != level
    ):
        raise ValueError("Incompatible sites or budget")
    return v


def edit(f, old, key):
    changed = set(old)
    touched = set()
    for j in key:
        kind, sites, *_ = f["chains"][j]
        if not touched.isdisjoint(sites) or not (
            kind == -1 and changed.isdisjoint(sites) or kind == 1 and changed.issuperset(sites)
        ):
            raise ValueError("Overlapping paths or wrong edit direction")
        touched.update(sites)
        changed.symmetric_difference_update(sites)
    return sorted(changed)


def closest(a, b):
    """Nearest integer to the exact signed ratio a/b. A tie goes to the even integer."""
    if type(a) is not int or type(b) is not int or b <= 0:
        raise ValueError("Expected integer units")
    q, r = divmod(a, b)
    return q + int(2 * r > b or 2 * r == b and q % 2)


def change(parent, child):
    x, y = (rf.cut.edge.units({"k_A2": z}) for z in (parent, child))
    return [closest((a - b) * SCALE, b) for a, b in zip(x, y, strict=True)]


def validate(row, key):
    if (
        set(row) != {"ids", "sites", "geometry", "k_A2", "net_atoms", "net_bonds"}
        or row["ids"] != list(key)
        or any(type(v) is not int for v in row["ids"])
        or row["geometry"] not in ("eligible", *rf.REJECTED)
        or len(row["sites"]) != 64
        or any(k not in "0123456789abcdef" for k in row["sites"])
        or type(row["net_atoms"]) is not int
        or abs(row["net_atoms"]) > 20
        or type(row["net_bonds"]) is not int
        or abs(row["net_bonds"]) > 38
    ):
        raise ValueError("Malformed single or pair term")
    if row["k_A2"] is not None:
        rf.cut.edge.units(row)


def expansion(f, items):
    """Evaluate individual compliance changes and nonadditive pair terms, in integer units."""
    keys = experiments(f)
    values = {}
    missing = 0
    for key, row in zip(keys, items, strict=True):
        validate(row, key)
        a = sum(f["chains"][i][0] * len(f["chains"][i][1]) for i in key)
        b = 2 * a - sum(f["chains"][i][0] for i in key)
        if (row["net_atoms"], row["net_bonds"]) != (a, b):
            raise ValueError("Unexpected carbon graph")
        values[key] = None if row["k_A2"] is None else change(f["k_A2"], row["k_A2"])
    out = []
    for key, term in values.items():
        if term is None or any(values[(i,)] is None for i in key):
            missing += 1
            out.append([0] * 4)
        elif len(key) == 1:
            out.append(term)
        else:
            out.append([v - values[key[:1]][d] - values[key[1:]][d] for d, v in enumerate(term)])
    return out, missing


def arrays(notes):
    keys = experiments(notes["features"])
    single = np.zeros((N, 4), np.int64)
    pair = np.zeros((N, N, 4), np.int64)
    for ids, v in zip(keys, notes["terms"], strict=True):
        if len(ids) == 1:
            single[ids[0]] = v
        else:
            i, j = ids
            pair[i, j] = pair[j, i] = v
    return single, pair


def angular(f, ratio):
    """Fractional change in compliance to the estimated worse signed margin per axis."""
    if ratio.ndim != 2 or ratio.shape[1] != 4 or ratio.dtype != np.int64:
        raise ValueError("Expected integer compliance changes on four axes")
    angles = np.array([[f["angles_mdeg"][q + s] for s in ("+", "-")] for q in AXES])
    factor = np.clip(1.0 + ratio / SCALE, 0.25, 4.0)
    lo = factor * angles.min(1) - 20.0
    hi = 40.0 - factor * angles.max(1)
    return np.rint(np.minimum(lo, hi) * SCALE).astype(np.int64)


def factors(data, features, ids):
    """Score whole programs. Input columns use the shared 0 to 96 index."""
    if (
        ids.ndim != 2
        or not 1 <= ids.shape[1] <= 8
        or not len(ids)
        or ids.dtype.kind not in "iu"
        or np.min(ids) < 0
        or np.max(ids) >= N
        or np.any(ids[:, 1:] <= ids[:, :-1])
    ):
        raise ValueError("Expected sorted programs")
    single, pair = data
    v = single[ids].sum(1)
    a = angular(features, v)
    for i, j in combinations(range(ids.shape[1]), 2):
        v += pair[ids[:, i], ids[:, j]]
    return a, angular(features, v)


def sources():
    paths = (
        Path("src/atompile/two_bridges.py"),
        Path("src/nanollm/workshop/two_bridges.py"),
        Path("scripts/workshop/two_bridges.py"),
    )
    if any(x.is_symlink() or not x.is_file() for x in paths):
        raise ValueError("Unexpected interaction source")
    return {x.as_posix(): digest(x) for x in paths}


def report(f, rows):
    config()
    coeff, missing = expansion(f, rows)
    if len({x["sites"] for x in rows}) != COUNT:
        raise ValueError("Repeated carbon set")
    return dict(
        version="bridge-interactions-1",
        protocol=PIN,
        features=f,
        inputs=rows,
        terms=coeff,
        scale=SCALE,
        missing_terms=missing,
        unresolved=sum(x["k_A2"] is None for x in rows),
        geometry=dict(Counter(x["geometry"] for x in rows)),
        catalog=catalog(f),
        source=sources(),
    )


def locked(pin):
    doc = read(INTERACTIONS, pin, LIMIT)
    if encode(report(doc["features"], doc["inputs"])) != INTERACTIONS.read_bytes():
        raise ValueError("Changed interaction report")
    return doc
