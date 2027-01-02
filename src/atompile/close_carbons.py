"""Which non-edge carbon pairs are close in a drawing, on its own and under load?

Indices always start at zero *within* the rotor. Only distances within the same
rotor enter the comparison. This check never assigns or updates a bond.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import gear_states
from . import held_shapes as h
from . import mesh_state as ms
from .fetch import digest

d = h.q.d
CFG = Path("configs/close-carbons.json")
PIN = "c8a79e526681638a75240c46bd3ec69c848aa9dfb19e74b12b7b10759e7d8493"
REPORT = Path("reports/close-carbons.json")
RAW = d.archive(REPORT)
LIMIT = 15_000_000
PARTS = ("driver", "follower")


def protocol():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Different scope or acceptance limits")
    cfg = json.loads(CFG.read_bytes())
    if (
        cfg["loaded_mesh"] != h.PRIOR
        or cfg["strict_A"][0] != ms.INNER[0]
        or cfg["strict_A"][-1] != ms.OUTER[0]
    ):
        raise ValueError("Inconsistent earlier release or carbon thresholds")
    return cfg


def find(body, xyz):
    """Strict 2 Å test. Return sorted (first, second, distance) in local atom order."""
    if (
        xyz.shape != body.x.shape
        or xyz.shape != (len(body.z), 3)
        or not np.isfinite(xyz).all()
        or not np.isin(body.z, [1, 6]).all()
    ):
        raise ValueError("Incomplete or invalid drawing")
    n = len(body.z)
    bonds = body.bonds
    if (
        bonds.ndim != 2
        or bonds.shape[1] != 2
        or bonds.dtype.kind not in "iu"
        or not len(bonds)
        or bonds.min() < 0
        or bonds.max() >= n
    ):
        raise ValueError("Invalid edges")
    a, b = np.sort(bonds.astype(np.int64), axis=1).T
    keys = n * a + b
    if (a == b).any() or len(np.unique(keys)) != len(keys):
        raise ValueError("Duplicate edge or self loop")
    sites = np.flatnonzero(body.z == 6)
    cut = ms.OUTER[0]
    i, j = sites[cKDTree(xyz[sites]).query_pairs(cut, output_type="ndarray")].T
    hits = np.setdiff1d(n * i + j, keys)
    u, v = hits // n, hits % n
    r = np.linalg.norm(xyz[u] - xyz[v], axis=1)
    return [[int(i), int(j), float(x)] for i, j, x in zip(u, v, r, strict=True) if x < cut]


def mapping(rows):
    result = {}
    for i, j, r in rows:
        if (
            type(i) is not int
            or type(j) is not int
            or not 0 <= i < j
            or type(r) is not float
            or not 0 < r < ms.OUTER[0]
            or (i, j) in result
        ):
            raise ValueError("Invalid or duplicated close pair")
        result[i, j] = r
    if list(result) != sorted(result):
        raise ValueError("Noncanonical close pair order")
    return result


def annotation(body, isolated, pairs):
    """Measure each named pair in both baselines, even if above the cutoff."""
    adjacent = defaultdict(set)
    for i, j in body.bonds:
        adjacent[int(i)].add(int(j))
        adjacent[int(j)].add(int(i))

    def radius(k):
        return float(np.linalg.norm(body.x[k, :2]))

    rows = []
    for i, j in sorted(set(pairs)):
        if not 0 <= i < j < len(body.z) or j in adjacent[i] or body.z[i] != 6 or body.z[j] != 6:
            raise ValueError("Expected a non-edge between carbon sites")
        both = sorted(k for k in adjacent[i] & adjacent[j] if body.z[k] == 6)
        rows.append(
            dict(
                sites=[i, j],
                anchors=int(body.hub[i]) + int(body.hub[j]),
                radii_A=[radius(i), radius(j)],
                common_carbons=both,
                original_A=float(np.linalg.norm(body.x[i] - body.x[j])),
                isolated_A=float(np.linalg.norm(isolated[i] - isolated[j])),
            )
        )
    return rows


def control(body, saved, limits):
    """Recover forces and classify numerical accuracy separately from proximity."""
    arr = np.asarray(saved["atoms"], dtype="<f8")
    if arr.shape != (len(body.z), 6):
        raise ValueError("Expected six columns per isolated atom")
    data = gear_states.array(len(arr), arr.tobytes(), saved["state_sha256"])
    x, f = data[:, :3], data[:, 3:]
    if not np.array_equal(x[body.hub], body.x[body.hub]):
        raise ValueError("Isolated anchor moved")
    checks = dict(
        residual_eV_A=float(np.linalg.norm(f[~body.hub])),
        net_eV_A=float(np.linalg.norm(f.sum(axis=0))),
        moment_eV=float(np.linalg.norm(np.cross(x, f).sum(axis=0))),
        fresh_eV=saved["fresh_eV"],
        fresh_eV_A=saved["fresh_eV_A"],
    )
    if not all(type(v) is float and v >= 0 and np.isfinite(v) for v in checks.values()):
        raise ValueError("Invalid residual")
    reasons = [k for k, v in checks.items() if v > limits[k]]
    detail = saved["solver"]["refine"]
    if detail["finish"] != "tolerance" or not 0 <= detail["residual_eV_A"] <= limits["target_eV_A"]:
        reasons.append("solver")
    graph = ms.graph(body.z, x, body.bonds)
    for k in ("lost", "inner"):
        if graph[k]:
            reasons.append(k)
    return x, dict(
        checks=checks,
        reasons=reasons,
        connectivity=graph,
        state_sha256=saved["state_sha256"],
        energy_eV=saved["energy_eV"],
    )


def compare_pose(shapes, row, atoms):
    """Check both components against the recorded counts before matching identities."""
    entry = h.entry(row["measurement_json"])
    out = dict(
        key=row["key"],
        drawing=row["drawing"],
        status=row["status"],
        state_sha256=row["state_sha256"],
        source_key=row["source_key"],
    )
    if row["state_sha256"] is None:
        if atoms is not None or row["extra_cc"] is not None or row["status"] == "usable":
            raise ValueError("Credit or atom data on a missing state")
        return dict(**out, pairs=None)
    if atoms is None:
        raise ValueError("Missing endpoint")
    data = gear_states.array(h.q.SITES, gear_states.packed(atoms), row["state_sha256"])
    frame = h.mesh.place(shapes, row)
    n = len(frame.driver.z)
    pairs = {}
    total = 0
    for k, body, x in (
        ("driver", frame.driver, data[:n, :3]),
        ("follower", frame.follower, data[n:, :3] - frame.axis),
    ):
        start = entry["start"][k]["connectivity"]["extra_cc"]
        end = entry["final"][k]["connectivity"]["extra_cc"]
        pairs[k] = find(body, x)
        if start or end != len(pairs[k]):
            raise ValueError("Unexpected initial pairs or different endpoint count")
        total += end
    if bool(total) != row["extra_cc"]:
        raise ValueError("Different sensitivity flag")
    return dict(**out, pairs=pairs)


def inputs(db):
    cfg = protocol()
    if db.sha256 != cfg["held_shapes"] or d.stamp(h.task(db)[1]) != cfg["report"]:
        raise ValueError("Different signed measurements")
    h.grade(db)
    shapes = h.library(db)
    if len(shapes) != cfg["rotors"] or any(find(b, b.x) for b in shapes.values()):
        raise ValueError("Expected the seven drawings with no initial extra C-C pairs")
    return shapes


def stream(db, panel, requests):
    """Scan an archive once. Materialize the selected atom arrays only."""
    targets = {}
    for target, source in requests:
        offset = source["offset"]
        if type(offset) is not int or offset < 0 or offset in targets or not source["state_sha256"]:
            raise ValueError("Invalid or repeated state offset")
        targets[offset] = (target, source)
    for offset, batch in enumerate(db.batches("states", panel, batch_size=1)):
        if batch.num_rows != 1:
            raise ValueError("Expected one state per batch")
        if offset not in targets:
            continue
        target, source = targets.pop(offset)
        (state,) = batch.to_pylist()
        if (
            state["key"] != source["key"]
            or state["panel"] != panel
            or state["state_sha256"] != source["state_sha256"]
        ):
            raise ValueError("State and request differ")
        yield target, state
    if targets:
        raise ValueError("Missing atom arrays")


def history(shapes, prior, requests):
    if prior.sha256 != h.PRIOR:
        raise ValueError("Expected the original Loaded Mesh")
    for name, body in h.mesh.library(prior).items():
        if name == h.mesh.CONTROL:
            continue
        if not all(
            np.array_equal(getattr(body, k), getattr(shapes[name], k))
            for k in ("z", "x", "bonds", "hub")
        ):
            raise ValueError("Different historical rotor order or geometry")
    sources = {row["key"]: (row, item) for row, item in h.mesh.sequence(prior, "practice")}
    for r in requests:
        if r["source_key"] is None:
            continue
        src, item = sources.pop(r["source_key"])
        if (
            d.encode(item["record"]).decode() != r["measurement_json"]
            or d.encode(item["check"]).decode() != r["audit_json"]
            or src["state_sha256"] != r["state_sha256"]
        ):
            raise ValueError("Historical reference changed")
        if r["state_sha256"] is not None:
            yield r, src


def measurements(db, prior, shapes):
    requests = list(h.sequence(db))
    old = history(shapes, prior, requests)
    new = ((r, r) for r in requests if r["offset"] is not None)
    found = {r["key"]: compare_pose(shapes, r, None) for r in requests if r["state_sha256"] is None}
    for source, split, which in ((db, h.PART, new), (prior, "practice", old)):
        for r, atoms in stream(source, split, which):
            k = r["key"]
            if k in found:
                raise ValueError("Repeated pose")
            found[k] = compare_pose(shapes, r, atoms)
    if len(found) != len(requests):
        raise ValueError("Incomplete signed pose sequence")
    return [found[r["key"]] for r in requests]


def panel(pairs, base, thresholds):
    """Compare one rotor with its own baseline on exactly the available poses."""
    hits = Counter()
    overlap = Counter()
    counts = Counter()
    visits = {str(t): 0 for t in thresholds}
    shortest = None
    for values in pairs:
        current = mapping(values)
        shared = set(current) & base
        overlap["any_shared"] += int(bool(shared))
        overlap["only_shared"] += int(bool(current) and len(shared) == len(current))
        overlap["any_additional"] += int(bool(set(current) - base))
        overlap["any_absent"] += int(bool(base - set(current)))
        overlap["same_set"] += int(set(current) == base)
        overlap["shared_instances"] += len(shared)
        hits.update(current.keys())
        counts[len(current)] += 1
        if current:
            r = min(current.values())
            shortest = r if shortest is None else min(shortest, r)
            for t in thresholds:
                visits[str(t)] += int(r < t)
    return dict(
        states=len(pairs),
        instances=sum(hits.values()),
        distinct=len(hits),
        in_every_state=sum(n == len(pairs) for n in hits.values()),
        pairs_per_state={str(k): v for k, v in sorted(counts.items())},
        shortest_A=shortest,
        states_below_A=visits,
        overlap=dict(overlap),
        frequency=[[i, j, n] for (i, j), n in sorted(hits.items())],
    )


def summarize(shapes, rows, controls):
    cfg = protocol()
    names = sorted(shapes)
    if (
        set(controls) != set(names)
        or len(rows) != cfg["poses"]
        or len({r["key"] for r in rows}) != len(rows)
        or sum(r["pairs"] is not None for r in rows) != cfg["states"]
    ):
        raise ValueError("Incomplete collection")
    groups = defaultdict(list)
    outcomes = Counter()
    stops = []
    for r in rows:
        s = r["status"]
        outcomes[s] += 1
        if (
            r["drawing"] == "S8"
            or r["drawing"] not in shapes
            or (r["pairs"] is None) != (r["state_sha256"] is None)
        ):
            raise ValueError("Inconsistent pose")
        if r["pairs"] is None:
            if s == "usable":
                raise ValueError("Missing usable state")
            stops.append(r["key"])
            continue
        for part, name in zip(PARTS, ("S8", r["drawing"]), strict=True):
            groups[name, s].append(r["pairs"][part])
    analysis = {}
    for name in names:
        body = shapes[name]
        x, info = control(body, controls[name], cfg["limits"])
        absent = find(body, x)
        base = set(mapping(absent))
        if len(base) != info["connectivity"]["extra_cc"]:
            raise ValueError("Isolated count mismatch")
        blocks = {s: groups[name, s] for s in sorted(outcomes)}
        blocks["all"] = [a for seq in blocks.values() for a in seq]
        union = base.union(*(mapping(a) for a in blocks["all"]))
        cards = annotation(body, x, union)
        analysis[name] = dict(
            isolated=info,
            isolated_pairs=absent,
            identities=cards,
            by_status={k: panel(v, base, cfg["strict_A"]) for k, v in blocks.items() if v},
        )
    return dict(
        protocol=PIN,
        held_shapes=cfg["held_shapes"],
        loaded_mesh=cfg["loaded_mesh"],
        poses=len(rows),
        observed=cfg["states"],
        missing=stops,
        status=dict(outcomes),
        pose_sha256=d.stamp(rows),
        rotors=analysis,
    )
