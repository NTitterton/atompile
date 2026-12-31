"""Export the static displacement field from both experiments in matched atom order."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

from atompile.fetch import digest

if __package__:
    from . import contact_bending as study
    from . import gallery_alignment as movies
else:
    import contact_bending as study
    import gallery_alignment as movies

m = study.m
held = m.held
D = held.score
STEP = 1e-4
LIMIT = 28_000_000
PREFIX = b"window.nanoBending = "
OUTPUT = Path("site/shifts.js")
RECEIPT = Path("reports/gallery-deflection.json")
VERSION = "gallery-deflection-1"


def decode(size, raw):
    """Decode exactly three signed integers per site, in the original order."""
    if type(size) is not int or not 0 < size <= 16000:
        raise ValueError("Invalid site count")
    data = base64.b64decode(raw, validate=True)
    if not 3 * size <= len(data) <= 9 * size:
        raise ValueError("Invalid shift length")
    row = np.empty(3 * size, dtype=np.float64)
    p = 0
    for j in range(len(row)):
        if p >= len(data):
            raise ValueError("Incomplete vector")
        value = data[p]
        p += 1
        if value == 128:
            if p + 2 > len(data):
                raise ValueError("Truncated escape")
            value = struct.unpack_from("<h", data, p)[0]
            p += 2
            if abs(value) < 128:
                raise ValueError("Noncanonical escape")
        elif value > 128:
            value -= 256
        row[j] = value * STEP
    if p != len(data):
        raise ValueError("Unused bytes")
    return row.reshape(size, 3)


def offsets(delta):
    """Round each component once. Store −127 to 127 directly and escape longer shifts."""
    if delta.ndim != 2 or delta.shape[1] != 3 or not len(delta):
        raise ValueError("Need one vector per site")
    v = np.rint(delta.reshape(-1) / STEP)
    if not np.isfinite(v).all() or v.min() < -32768 or v.max() > 32767:
        raise ValueError("Displacement out of range")
    ints = v.astype("<i2")
    short = np.abs(v) < 128
    data = np.empty((len(v), 3), dtype=np.uint8)
    data[:, 0] = np.where(short, ints, 128).astype(np.uint8)
    data[:, 1:] = ints.view(np.uint8).reshape(-1, 2)
    keep = np.ones_like(data, dtype=bool)
    keep[:, 1:] = ~short[:, None]
    raw = base64.b64encode(data[keep].tobytes()).decode("ascii")
    restored = decode(len(delta), raw)
    err = np.abs(restored - delta)
    if float(err.max()) > STEP / 2 + 1e-12:
        raise ValueError("Packing changed a component")
    return raw, float(np.linalg.norm(err, axis=1).max())


def drawing(body, part, numbers, coordinates, driver):
    """Cross-check the gallery's elements, bonds, site order and reference coordinates."""
    ids = np.frombuffer(base64.b64decode(part["indices"], validate=True), dtype="<u2")
    edges = np.frombuffer(base64.b64decode(part["bonds"], validate=True), dtype="<u2")
    xyz = body.x if driver else m.rotated(body.x, movies.BIAS) + D.AXIS
    if (
        len(ids) != part["atoms"]
        or len(set(ids)) != len(body.z)
        or part["atoms"] != len(body.z)
        or ids.max() >= len(numbers)
        or not np.array_equal(body.z, numbers[ids])
        or not np.array_equal(body.bonds.ravel(), edges)
        or not np.allclose(xyz, coordinates[ids], atol=2e-12, rtol=0)
    ):
        raise ValueError("Different atoms in the 3D view")


def gallery(shapes):
    movies.settings()
    models = movies.existing(movies.atlas.OUT, movies.atlas.PREFIX.encode())
    extra = movies.existing(movies.trades.OUTPUT, movies.trades.PREFIX)

    def load(k, dtype):
        return np.frombuffer(
            b"".join(base64.b64decode(a[k], validate=True) for a in (models, extra)), dtype=dtype
        )

    numbers = load("z", np.uint8)
    coordinates = load("xyz", "<f8").reshape(len(numbers), 3)
    drawing(shapes["S8"], models["driver"], numbers, coordinates, True)
    designs = models["designs"] | extra["designs"]
    for name in D.NAMES:
        drawing(shapes[name], designs[name]["follower"], numbers, coordinates, False)
    record = json.loads(movies.RECEIPT.read_bytes())
    if digest(movies.OUT) != record["sha256"]:
        raise ValueError("Changed launch viewer")
    runs = movies.existing(movies.OUT, movies.PREFIX)["runs"]
    full = {(r["drawing"], r["position"], r["direction"], r["setting"]): r for r in runs}
    if len(full) != len(runs) or len(full) != movies.COUNT:
        raise ValueError("Missing launch")
    return full


def launch(row, movie):
    key = row["source"], row["position"], row["direction"], row["alignment"]
    clip = movie[key]
    report = clip["grades"][D.FINE]
    peak = report["windows"][0]
    frames = np.frombuffer(base64.b64decode(clip["frames"], validate=True), dtype="<f8").reshape(
        -1, 4
    )
    hits = np.flatnonzero(frames[:, 0] == row["time_ps"])
    pose = [row["time_ps"], row["driver_rad"], row["follower_rad"] - movies.BIAS, row["rigid_nN"]]
    if (
        clip["drawing"] != row["source"]
        or peak["peak_ps"] != row["time_ps"]
        or abs(peak["peak_nN"] - row["rigid_nN"]) > 1e-10
        or report["trace"] != row["trace_sha256"]
        or len(hits) != 1
        or not np.allclose(frames[hits[0]], pose, atol=1e-10, rtol=0)
    ):
        raise ValueError("Changed launch angle, time or peak")
    return int(hits[0])


def control(shapes, points):
    result = {}
    for name in D.NAMES:
        bodies = shapes["S8"], shapes[name]
        xyz = np.vstack(points[name, m.SPANS[0]]).astype("<f8")
        z = np.concatenate([a.z for a in bodies])
        if xyz.shape != (len(z), 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid reference coordinates")
        result[name] = dict(
            atoms=len(z),
            driver=len(bodies[0].z),
            elements=hashlib.sha256(z.astype(np.uint8).tobytes()).hexdigest(),
            xyz=base64.b64encode(xyz.tobytes()).decode("ascii"),
        )
    return result


def observation(row, sample, record, points, reference, cfg):
    if not row["valid"]:
        if record != m.excluded(row):
            raise ValueError("Invalid hold given a grade")
        return None, 0, 0.0
    if sample.row != row:
        raise ValueError("Displacement from a different trial")
    near = m.displacements(sample, points, cfg)
    if record != m.calculation(sample, record["separated"], reference, near, cfg):
        raise ValueError("Different full-precision force, energy or displacement")
    if record["metrics"] is None:
        return None, 0, 0.0
    x = m.pose(points, row)
    raw, error = offsets(sample.values[:, :3] - x)
    values = dict(
        shift=raw,
        held_nN=row["held_nN"],
        excess_eV=record["metrics"]["excess_eV"],
        driver=near["isolated"]["driver"],
        follower=near["isolated"]["follower"],
    )
    return values, len(x), error


def pack(args):
    db = held.evidence(args.folder, sha256=args.manifest)
    cfg, meta = study.run_id(args, db)
    shapes = held.library(db)
    movies_by_key = gallery(shapes)
    if digest(study.BASE) != args.separated or digest(study.OUT) != args.bending:
        raise ValueError("Different reference or comparison")
    reference, points = study.references(shapes, cfg, meta, "validate", None, None)
    if reference["issues"]:
        raise ValueError("Invalid separated reference")
    contacts = list(held.contacts(db))
    rows = study.source.read(study.RAW, study.LIMIT)
    summary = m.paired(contacts, rows)
    expected = dict(
        **meta,
        reference=args.separated,
        archive=digest(study.RAW),
        payload=D.stamp(rows),
        **summary,
    )
    if study.encode(expected) != study.OUT.read_bytes():
        raise ValueError("Analysis does not reproduce")
    data = []
    stream = held.states(db, "relaxed")
    largest = 0.0
    sites = 0
    for row, record in zip(contacts, rows, strict=True):
        sample = next(stream) if row["relaxed_row"] is not None else None
        values, n, error = observation(row, sample, record, points, reference, cfg)
        sites += n
        largest = max(largest, error)
        head = {
            k: row[k]
            for k in (
                "id",
                "source",
                "position",
                "direction",
                "alignment",
                "drawing",
                "time_ps",
                "driver_rad",
                "follower_rad",
                "rigid_nN",
                "flags",
                "stop",
            )
        }
        data.append(
            dict(**head, checks=record["checks"], frame=launch(row, movies_by_key), observed=values)
        )
        if len(data) % 64 == 0:
            print("Compared", len(data), "of", len(contacts), flush=True)
    valid = sum(r["observed"] is not None for r in data)
    if next(stream, None) is not None or valid != summary["valid"] or len(data) != 256:
        raise ValueError("Incomplete or extra holds")
    header = dict(
        version=VERSION,
        source=args.bending,
        reference=args.separated,
        manifest=db.sha256,
        launches=digest(movies.OUT),
        step_A=STEP,
        axis_A=D.AXIS,
    )
    dataset = dict(**header, shapes=control(shapes, points), trials=data)
    body = PREFIX + study.encode(dataset).rstrip(b"\n") + b";\n"
    if b"<" in body or len(body) > LIMIT or largest > math.sqrt(3) * STEP / 2 + 1e-12:
        raise ValueError("Invalid displacement file")
    note = dict(
        **header,
        sha256=hashlib.sha256(body).hexdigest(),
        bytes=len(body),
        trials=len(data),
        valid=valid,
        sites=sites,
        max_error_A=largest,
        exporter=digest(Path(__file__)),
    )
    if args.mode == "record":
        study.peaks.f.budget(OUTPUT.parent, args.reserve_gb, len(body) + 2_000_000)
    study.op.write_once(OUTPUT, body, args.mode != "record")
    study.op.write_once(RECEIPT, study.encode(note), args.mode != "record")
    print(digest(RECEIPT), sites, "sites", valid, "observations", largest, "Å", len(body), "bytes")
    return note


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "verify"))
    p.add_argument("--folder", type=Path, required=True)
    for name in ("manifest", "measured", "separated", "bending"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--reserve-gb", type=float, default=8)
    args = p.parse_args()
    if args.mode == "record" and any(f.is_symlink() or f.exists() for f in (OUTPUT, RECEIPT)):
        p.error("Choose unused outputs")
    pack(args)


if __name__ == "__main__":
    main()
