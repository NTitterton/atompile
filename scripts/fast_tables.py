"""Compute rough continuous motion from stationary contact scans. Never open cycle grades."""

from __future__ import annotations

import argparse
import io
import json
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import field_summary as source
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import fast_estimates as fe
from nanollm.gears import fast_turn as ft
from nanollm.gears import parts, turn_live
from nanollm.gears.tournament import fingerprint

cf = source.cf
CONFIG = Path("configs/fast-turns.json")
PIN = "df463301376ee90cb920a8f5bb4667da3ffdd7dcd041ac9816f9eeca8c6c0f06"
DEST = Path("examples/drive/fast-turns.parquet")
RECEIPT = Path("reports/fast-turns.json")


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different estimation plan")
    spec = json.loads(CONFIG.read_bytes())
    grid = spec["grid"]
    if (
        source.recipe()["parent"] != spec["parent"]
        or spec["contact"] != source.PIN
        or digest(Path("reports/full-menu.json")) != spec["schedule"]
        or digest(turn_live.RECIPES) != spec["physics"]
        or tuple(grid["loads"]) != fe.LOADS
        or tuple(grid["pitches"]) != fe.NOMINAL
        or tuple(grid["stress"]) != fe.ta.CASES
        or tuple(grid["clocks"]) != cf.CLOCKS
        or grid["steps_per_pitch"] != ft.TICKS
        or grid["placements"] != math.prod(fe.SHAPE[:4])
        or grid["cases"] != math.prod(fe.SHAPE)
        or tuple(spec["inputs"]) != fe.MEASURES
        or len(fe.MEASURES) * len(fe.ta.CASES) != cf.WIDTH
    ):
        raise ValueError("Different grid")
    return spec


def pair(mesh, cad):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        turn_live.setup(root, mesh)
        bodies = parts.Mesh.parse(mesh, root / parts.REFERENCE)
        if [z.origin for z in (bodies.driver, bodies.follower)] != [
            cad[k] for k in mesh.split("-")
        ]:
            raise ValueError("Wrong reference part")
        return ft.Pair.read(bodies)


def scans(snapshot, split, cad):
    previous = set()
    current = None
    for batch in snapshot.batches(source.TABLE, split, batch_size=len(cf.AXIAL)):
        (mesh, i, clock), ids, _ = source.consume(batch, split)
        if ids != tuple(cad[k] for k in mesh.split("-")):
            raise ValueError("Different field provenance")
        a, b = (int(k[1:]) for k in mesh.split("-"))
        rows = math.lcm(a, b) * source.STEPS
        if current is None:
            current = mesh, clock
            if current in previous:
                raise ValueError("Repeated grid")
            data = np.empty((25, 13, rows, 49, 8), np.float32)
            wanted = 0
        if (mesh, clock) != current or i != wanted:
            raise ValueError("Unordered static fields")
        for j, name in enumerate(parts.OBSERVABLES):
            data[i, ..., j] = source.vector(batch, name, rows * 49).reshape(13, rows, 49)
        wanted += 1
        if wanted == 25:
            if not np.isfinite(data).all() or (data[..., 6:] < 0).any():
                raise ValueError("Nonfinite contact scan")
            previous.add(current)
            current = None
            yield mesh, clock, data
    if current is not None or len(previous) != 3 * len(source.bank.GEARS[split]):
        raise ValueError("Missing scans")


def row(screen, load, pitch, cold):
    a = screen.drive(load, pitch, cold=cold)
    if a[0] == 3:
        err = abs(a[10] - a[11] - a[13]) / max(1e-8, a[12], a[11], abs(a[13]))
        if abs(err - a[8]) > 1e-12 or a[12] + 1e-8 < a[10] or a[11] < 0:
            raise ValueError("Inconsistent estimated energy balance")
    return a[1], np.r_[a[0], a[2:10]]


def estimate(grid, mesh, params, cfg):
    spans = cf.spans(mesh)
    step = cf.spacing(mesh)
    result = np.empty((*fe.SHAPE[1:3], *fe.SHAPE[4:], 9))
    ticks = 0
    clipped = 0
    for x in range(1, 24):
        for y in range(1, 12):
            baseline = ft.Screen(params, spans[x], grid[x, y])
            entries = result[x - 1, y - 1]
            for j, case in enumerate(fe.SETTINGS):
                rule = cfg["nominal"] if j < 2 else cfg[case]
                cold = rule.get("cold", False)
                pitch = fe.NOMINAL[j] if j < 2 else rule["pitch_ps"]
                if case in ("near", "far"):
                    ds, dz = rule["span_delta"], rule["axial_delta"]
                    coordinate = x + ds / step
                    clipped += int(coordinate < 0 or coordinate > 24) * len(fe.LOADS)
                    values = ft.mix(grid, coordinate, y + dz)
                    span = float(np.clip(spans[x] + ds, spans[0], spans[-1]))
                    screen = ft.Screen(params, span, values, scale=rule["scale"])
                else:
                    screen = baseline
                for i, load in enumerate(fe.LOADS):
                    count, entry = row(screen, load * rule.get("load_multiplier", 1), pitch, cold)
                    ticks += int(count)
                    entries[i, j] = entry
    return np.round(result, 6), ticks, clipped


def build(snapshot):
    spec = settings()
    cases = json.loads(turn_live.RECIPES.read_bytes())["cases"]
    if tuple(cases) != fe.ta.CASES:
        raise ValueError("Unexpected case order")
    info = json.loads(source.REPORT.read_bytes())
    if snapshot.sha256 != spec["parent"] or snapshot.tables(source.TABLE) != info["inputs"]:
        raise ValueError("Wrong static fields")
    params = {mesh: pair(mesh, info["cad"]) for mesh in cf.PAIRS}
    report = dict(
        spec=PIN,
        source=snapshot.sha256,
        fields=digest(source.REPORT),
        cad=info["cad"],
        params={k: asdict(v) for k, v in params.items()},
        ticks=0,
        clipped=0,
        code={
            Path(p).name: digest(Path(p))
            for p in (__file__, ft.__file__, ft.CODE, fe.__file__, source.__file__)
        },
        flags=list(ft.FLAGS),
        scans={},
    )
    grid = np.full((*fe.SHAPE, 9), np.nan)
    for split in source.bank.GEARS:
        for mesh, clock, data in scans(snapshot, split, info["cad"]):
            idx, k = cf.PAIRS.index(mesh), cf.CLOCKS.index(clock)
            values, ticks, clipped = estimate(data, mesh, params[mesh], cases)
            key = f"{mesh}-k{clock}"
            if key in report["scans"]:
                raise ValueError("Repeated clock")
            grid[idx, :, :, k] = values
            report["ticks"] += ticks
            report["clipped"] += clipped
            report["scans"][key] = dict(
                ticks=ticks,
                clipped=clipped,
                rows=int(values[..., 0].size),
                hash=fe.ta.array_key(values),
                states=dict(
                    zip(
                        ft.STATES,
                        np.bincount(values[..., 0].astype(int).ravel(), minlength=4).tolist(),
                        strict=True,
                    )
                ),
            )
            print(key, report["scans"][key], flush=True)
    return fe.Estimates(grid), report


def read(path=DEST, receipt=RECEIPT):
    doc = json.loads(receipt.read_bytes())
    if (
        doc["spec"] != PIN
        or doc["source"] != settings()["parent"]
        or doc["fields"] != digest(source.REPORT)
        or doc["cases"] != math.prod(fe.SHAPE)
        or doc["bytes"] != path.stat().st_size
        or doc["scans_sha256"] != fingerprint(doc["scans"])
        or doc["code"]
        != {
            Path(p).name: digest(Path(p))
            for p in (__file__, ft.__file__, ft.CODE, fe.__file__, source.__file__)
        }
    ):
        raise ValueError("Different physics receipt")
    return fe.Estimates.load(path, sha256=doc["sha256"])


def run(a):
    if (
        any(p.resolve().is_relative_to(a.snapshot.resolve()) for p in (a.out, a.receipt))
        or a.out.resolve() == a.receipt.resolve()
    ):
        raise ValueError("Keep outputs separate")
    if not a.verify and (a.out.exists() or a.receipt.exists()):
        raise FileExistsError("Choose new paths or use --verify")
    expected, report = build(Snapshot(a.snapshot, sha256=settings()["parent"]))
    if not a.verify:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        pq.write_table(
            expected.table(),
            buf,
            compression="zstd",
            compression_level=8,
            use_dictionary=["mesh", "setting", "status"],
            row_group_size=15180,
        )
        with a.out.open("xb") as stream:
            stream.write(buf.getvalue())
    report.update(
        bytes=a.out.stat().st_size,
        sha256=digest(a.out),
        scans_sha256=fingerprint(report["scans"]),
        cases=int(math.prod(fe.SHAPE)),
    )
    if not a.verify:
        atomic_json(a.receipt, report)
    if report != json.loads(a.receipt.read_bytes()) or not np.array_equal(
        read(a.out, a.receipt).data, expected.data
    ):
        raise ValueError("Motion estimates differ")
    print(report["ticks"], report["bytes"], report["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=source.ROOT)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--receipt", type=Path, default=RECEIPT)
    p.add_argument("--verify", action="store_true")
    pa.set_cpu_count(1)
    run(p.parse_args())
