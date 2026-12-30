"""Audit the complete bidirectional rotations of the fixed-rim intervention study."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import fixed_rim_measures as measure

study, c, a = measure.study, measure.c, measure.a
GRID = Path("reports/fixed-rim-grids.json")
REPORT = Path("reports/fixed-rim.json")
ROWS = Path("reports/fixed-rim-costs.json.gz")
LIMIT = 6_000_000
SCALE = 2 * c.DENOM


def recover(root, info):
    """Require the disjoint, completed repeat intervals to cover exactly all installations."""
    data = measure.inventory(root, info)
    paths = {}
    for path in root.glob("repeat-*-*.json"):
        prefix, start, end = path.stem.split("-")
        lft, rgt = int(start), int(end)
        if (
            path.is_symlink()
            or prefix != "repeat"
            or not 0 <= lft < rgt <= measure.N
            or path.name != f"repeat-{lft}-{rgt}.json"
            or lft in paths
            or path.stat().st_size > 25000
            or path.read_bytes() != a.WRITE(data[lft:rgt])
        ):
            raise ValueError("Unmatched repeat history")
        paths[lft] = rgt
    cursor = 0
    for left in sorted(paths):
        if cursor != left:
            raise ValueError("Gap or overlap in grid repeats")
        cursor = paths[left]
    if cursor != measure.N:
        raise ValueError("Missing signed-load repeat")
    return data


def panels(job, ticks):
    if ticks.shape != (len(job["words"]), 512, 36) or ticks.dtype != np.dtype("<i4"):
        raise ValueError("Expected all 512 angles for every drawing and torque")
    c.valid(ticks)
    table = {}
    for word, values in zip(job["words"], ticks, strict=True):
        square = c.square(values)
        cost = square.sum(0)
        missed = values < -c.MAX
        clipped = (np.abs(values.astype(np.int64)) > c.CLIP) & ~missed
        # Recompute after separating the two quarter grids and clipping on each.
        alt = np.zeros(36, dtype=np.int64)
        for phase in (0, 1):
            z = values[phase::2].astype(np.int64)
            penalty = np.minimum(np.abs(z), c.CLIP)
            penalty[z < -c.MAX] = c.MISS
            alt += np.einsum("ij,ij->j", penalty, penalty)
        if not np.array_equal(alt, cost):
            raise ValueError("Different losses by phase")
        table[word] = dict(
            cost=cost.tolist(), missed=missed.sum(0).tolist(), clipped=clipped.sum(0).tolist()
        )
    return table


def validate_rows(info, rows):
    if not isinstance(rows, list) or len(rows) != measure.N or len(info["jobs"]) != measure.N:
        raise ValueError("Expected every new placement")
    for i, (job, row) in enumerate(zip(info["jobs"], rows, strict=True)):
        if job["site"] != i or sorted(row) != job["words"]:
            raise ValueError("Unrecognized fixed design")
        for item in row.values():
            if set(item) != {"cost", "missed", "clipped"} or any(
                type(v) is not list or len(v) != 36 or any(type(x) is not int or x < 0 for x in v)
                for v in item.values()
            ):
                raise ValueError("Invalid measured losses")
            for y, n, k in zip(item["cost"], item["missed"], item["clipped"], strict=True):
                if (
                    n + k > 512
                    or y < n * c.MISS**2 + k * c.CLIP**2
                    or y > n * c.MISS**2 + (512 - n) * c.CLIP**2
                ):
                    raise ValueError("Invalid clipping or missed pose charge")


def proof(grid, info):
    result = dict(total=0, stops=0, different=0, curves=0, maximum_ticks=0)
    if len(grid) != measure.N:
        raise ValueError("Missing comparison sites")
    for i, row in enumerate(grid):
        m = row["check"]
        job = info["jobs"][i]
        trials = 36 * sum(
            len(measure.direct_positions(i, k, w in job["main"]))
            for k, w in enumerate(job["words"])
        )
        if (
            row["site"] != i
            or set(m) != set(result)
            or any(type(v) is not int or v < 0 for v in m.values())
            or m["total"] != trials
            or m["maximum_ticks"] > info["slop"]
            or m["different"] + m["stops"] > trials
            or bool(m["maximum_ticks"]) != bool(m["different"])
            or not 512 <= m["curves"] <= 512 * len(job["words"])
        ):
            raise ValueError("Inconsistent direct comparison or failed repeat")
        for key, val in m.items():
            if key == "maximum_ticks":
                result[key] = max(result[key], val)
            else:
                result[key] += val
    return result


def signature(info, rows, word):
    """Report the maximum across settings. Every signed torque gets the same angle count."""
    answers = [row[word(job)] for row, job in zip(rows, info["jobs"], strict=True)]
    high = [max(r["cost"]) for r in answers]
    site = int(np.argmax(high))
    values = answers[site]["cost"]
    k = values.index(high[site])
    n = len(answers) * 36
    total = sum(sum(r["cost"]) for r in answers)
    job = info["jobs"][site]
    return dict(
        worst_ticks=max(high),
        worst=max(high) / SCALE,
        mean=total / (SCALE * n),
        mean_ticks_sum=total,
        worst_each_site=sum(high) / (SCALE * len(high)),
        offsets=[max(high[i : i + 8]) / SCALE for i in range(0, len(high), 8)],
        registers=[max(high[i::8]) / SCALE for i in range(8)],
        missed=sum(sum(r["missed"]) for r in answers),
        clipped=sum(sum(r["clipped"]) for r in answers),
        witness=dict(
            site=site,
            word=word(job),
            span_mA=job["span_mA"],
            axial_mA=job["axial_mA"],
            register=job["register"],
            torque=info["loads"][k],
        ),
    )


def difference(changed, ref):
    delta = changed["worst_ticks"] - ref["worst_ticks"]
    return dict(
        worst_ticks=delta,
        worst=delta / SCALE,
        percent=100 * delta / ref["worst_ticks"] if ref["worst_ticks"] else None,
        mean=changed["mean"] - ref["mean"],
        lower=sum(a < b for a, b in zip(changed["offsets"], ref["offsets"], strict=True)),
        tied=sum(a == b for a, b in zip(changed["offsets"], ref["offsets"], strict=True)),
    )


def grade(info, rows):
    validate_rows(info, rows)
    selected = info["assignments"]
    fixed = {}
    registered = {}
    for key in selected["fixed"]:
        fixed[key] = signature(info, rows, lambda _, k=key: selected["fixed"][k])
        registered[key] = signature(info, rows, lambda j, k=key: selected[str(j["register"])][k])
    subsets = [signature(info, rows, lambda _, w=word: w) for word in info["subsets"]]
    if len(subsets) != 32 or subsets[0] != fixed["1"] or subsets[-1] != fixed["16"]:
        raise ValueError("Different endpoints in the restoration check")
    effects = []
    for i, position in enumerate(info["positions"]):
        mask = 1 << i
        pairs = [
            subsets[j + mask]["worst_ticks"] - subsets[j]["worst_ticks"]
            for j in range(32)
            if not j & mask
        ]
        effects.append(
            dict(
                tooth=position,
                alone=difference(subsets[mask], subsets[0]),
                restore=difference(subsets[31 - mask], subsets[31]),
                improved=sum(d < 0 for d in pairs),
                tied=sum(d == 0 for d in pairs),
                changes_ticks=pairs,
            )
        )
    best = min(range(32), key=lambda i: (subsets[i]["worst_ticks"], info["subsets"][i]))
    return dict(
        fixed=fixed,
        registered=registered,
        primary=difference(fixed["16"], fixed["1"]),
        secondary=difference(registered["16"], registered["1"]),
        subsets=subsets,
        edits=effects,
        exploratory_best=best,
    )


def aggregate(info, seal, grid, rows):
    return dict(
        version="fixed-rim-result-1",
        spec=study.SPEC,
        designs=measure.WINNER,
        plan=seal,
        identity=measure.identity(),
        scorer=digest(Path(__file__)),
        grid=digest(GRID),
        costs=digest(ROWS),
        confirmed=proof(grid, info),
        settings=measure.N * len(info["loads"]),
        drawings=len(info["geometries"]),
        reactions=sum(len(job["words"]) for job in info["jobs"]) * 512 * 36,
        **grade(info, rows),
    )


def saved():
    if ROWS.is_symlink() or ROWS.stat().st_size > LIMIT:
        raise ValueError("Incorrect result payload")
    with gzip.open(ROWS, "rb") as fh:
        raw = fh.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized fixed-rim payload")
    doc = json.loads(raw)
    if raw != a.WRITE(doc):
        raise ValueError("Noncanonical result rows")
    return doc


def pack(root, pin, seal, verify):
    info = measure.fixed(pin, seal)
    inventory = recover(root, info)
    grid = [None] * measure.N
    rows = [None] * measure.N
    for k in range(measure.N)[:: -1 if verify else 1]:
        path, checks = measure.paths(root, k)
        job = info["jobs"][k]
        values = np.fromfile(path, dtype="<i4").reshape(-1, 512, 36)
        if verify:
            values = values[:, ::-1]
        rows[k] = panels(job, values)
        detail = inventory[k]
        grid[k] = dict(**detail, check=study.sweep.verify_file(checks, detail["direct"]))
    validate_rows(info, rows)
    proof(grid, info)
    body = a.WRITE(rows)
    if len(body) > LIMIT or ROWS.is_symlink():
        raise ValueError("Wrong fixed-rim score size")
    if not verify and not ROWS.exists():
        with ROWS.open("xb") as fh:
            fh.write(gzip.compress(body, mtime=0))
    if rows != saved():
        raise ValueError("Mismatched stored scores")
    study.sweep.record(GRID, grid, verify)
    report = aggregate(info, seal, grid, rows)
    study.sweep.record(REPORT, report, verify)
    return report


def check(pin, seal):
    """Offline score replay needs the committed roster and outcome records only."""
    if pin != measure.WINNER:
        raise ValueError("Use the submitted designs")
    selected = study.locked(pin)["designs"]
    info = study.sweep.verify_file(measure.PLAN, seal)
    if (
        info["designs"] != pin
        or info["spec"] != study.SPEC
        or info["source"] != measure.identity()
        or info["assignments"] != {k: measure.program(rows) for k, rows in selected.items()}
        or (info["positions"], info["subsets"])
        != measure.restorations(info["assignments"]["fixed"])
        or info["loads"] != list(measure.levels())
    ):
        raise ValueError("Different test conditions")
    doc = study.sweep.verify_file(REPORT, digest(REPORT))
    grid = study.sweep.verify_file(GRID, doc["grid"])
    if aggregate(info, seal, grid, saved()) != doc:
        raise ValueError("Different comparison on replay")
    return doc
