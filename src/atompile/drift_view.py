"""Inspect the directed motion of the same shaft in four measured sleeves, offline."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import drift_frames as frames
from .fetch import digest

PRECISION = 256


def compact(positions):
    """One signed byte per coordinate difference with a signed 16-bit escape for larger steps."""
    v = np.asarray(positions)
    if (
        v.ndim != 3
        or v.shape[2] != 3
        or len(v) == 0
        or not np.isfinite(v).all()
        or abs(v).max() > 63
    ):
        raise ValueError("Invalid trajectory")
    x = np.rint(v * PRECISION).astype(np.int32)
    delta = np.diff(x, axis=0, prepend=0).ravel()
    wide = np.abs(delta) > 127
    starts = np.arange(len(delta)) + 2 * (np.cumsum(wide) - wide)
    data = np.empty(len(delta) + 2 * int(wide.sum()), dtype=np.uint8)
    data[starts[~wide]] = delta[~wide].astype(np.uint8)
    j = starts[wide]
    data[j] = 128
    data[j + 1] = (delta[wide] & 255).astype(np.uint8)
    data[j + 2] = ((delta[wide] >> 8) & 255).astype(np.uint8)
    return base64.b64encode(data).decode("ascii")


def package(report, graphs, raw, reference):
    """Embed atomic samples and all eight independent peak measurements per sleeve."""
    if len(graphs) != len(frames.ARMS) or {r["arm"] for r in graphs} != set(frames.ARMS):
        raise ValueError("Missing sleeve")

    def group(role):
        g = next(r for r in graphs if r["arm"] == role)
        trials = [r for r in report["measurements"] if r["arm"] == role]
        if [r["seed"] for r in trials] != report["settings"]["seeds"] or g["seed"] != trials[0][
            "seed"
        ]:
            raise ValueError("Different heating draws")
        r = reference[role]
        values = frames.inspect_frame_table(raw[role], g)
        if g["result_sha256"] != r["result_sha256"] or trials[0]["sha256"] != r["result_sha256"]:
            raise ValueError("Different seed or trajectory")
        frames.compare(g, r, values)
        z = np.array(r["shaft_center_angstrom"])[:, 2]
        drift = z - z[0]
        if abs(abs(drift).max() - trials[0]["max_axial_drift_angstrom"]) > 1e-9:
            raise ValueError("Trace and peak disagree")
        stride = frames.STEP // report["settings"]["sample_every"]
        return dict(
            name=g["bearing"],
            n=g["shaft_count"],
            z=g["atomic_numbers"],
            bonds=g["bond_index"],
            fixed=g["fixed_indices"],
            motion=compact(values[:, :, 0]),
            displacement=np.round(drift[::stride], 6).tolist(),
            initial=float(z[0]),
            peaks=[r["max_axial_drift_angstrom"] for r in trials],
            strength=[r["tail_momentum_ratio"] for r in trials],
            seed=g["seed"],
            sha256=g["result_sha256"],
        )

    return dict(
        frames=frames.N,
        scale=PRECISION,
        dt=frames.STEP * report["settings"]["dt_ps"],
        seeds=report["settings"]["seeds"],
        groups=[group(k) for k in frames.ARMS],
    )


def read(snapshot, sha256=None):
    m = snapshot / "manifest.json"
    sha = digest(m)
    if sha256 is not None and sha != sha256:
        raise ValueError("Wrong AtomPile snapshot")
    files = json.loads(m.read_bytes())["files"]

    def file(k):
        src = snapshot / k
        if src.is_symlink() or digest(src) != files[k]["sha256"]:
            raise ValueError("Changed bearing evidence")
        return src

    graph = file(f"data/{frames.GRAPH}/reference/parts.parquet")
    raw = {k: file(f"data/{frames.FRAMES}/diagnostic/{k}.parquet") for k in frames.ARMS}
    parent = file("data/bearing_drift/diagnostic/runs.parquet")
    report = json.loads(file("provenance/drift/report.json").read_bytes())
    rows = pq.ParquetFile(parent).read().to_pylist()
    refs = {r["policies"][0]: r for r in rows if r["seed"] == report["settings"]["seeds"][0]}
    return dict(
        manifest=sha, **package(report, pq.ParquetFile(graph).read().to_pylist(), raw, refs)
    )


def export(snapshot, output, sha256=None):
    if (
        output.suffix.lower() != ".html"
        or output.resolve().is_relative_to(snapshot.resolve())
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Use a fresh HTML file outside the dataset")
    data = read(snapshot, sha256)
    template = Path(__file__).with_name("drift.html").read_text()
    if template.count("__MEASUREMENTS__") != 1:
        raise ValueError("Missing replay template")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("__MEASUREMENTS__", raw))
    return dict(
        manifest=data["manifest"],
        sha256=digest(output),
        cases=len(data["groups"]),
        time_points=data["frames"],
        seed=data["seeds"][0],
    )
