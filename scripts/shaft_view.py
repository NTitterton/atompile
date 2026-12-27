"""Export one measured flexible trajectory with local shaft and tooth speed probes."""

from __future__ import annotations

import argparse
import base64
import gzip
import html
import json
import math
import re
from pathlib import Path

import numpy as np

from atompile.snapshot import Snapshot
from nanollm.bevel import dynamics as d
from nanollm.bevel import launch_checks as ck
from nanollm.bevel import launch_data as data

TEMPLATE = Path(__file__).with_suffix(".html")
CREDIT = Path("third_party/Diamond_Machine_Parts.LICENSE")
MODES = {"instant", "average"}


def pack(values):
    return base64.b64encode(gzip.compress(values.tobytes(), compresslevel=6, mtime=0)).decode(
        "ascii"
    )


def sites(table):
    """One byte per site carries the part, atom type and the two sensor masks."""
    ids, z, name, mode, rim = (
        table[k].to_pylist() for k in ("site", "number", "component", "actuation", "rim")
    )
    parts = ["tube_b", "tube_a", "gear_a", "gear_b"]
    labels = [
        parts.index(v) + 4 * (n == 1) + 8 * edge + 16 * (mark in ("motor", "load"))
        for n, v, mark, edge in zip(z, name, mode, rim, strict=True)
    ]
    if (
        ids != list(range(data.N))
        or set(z) != {1, 6}
        or mode.count("motor") != 435
        or mode.count("load") != 435
        or sum(rim) != 960
    ):
        raise ValueError("Unexpected assembly")
    return np.array(labels, dtype="u1")


def motion(frames, meta):
    """Quantize positions to hundredths of an angstrom. Difference after rounding."""
    states = []
    for i, frame in enumerate(frames):
        x = frame.positions
        if (
            frame.step != i * meta["steps_per_block"]
            or frame.run != meta["run"]
            or frame.time_ps != i * 0.25
            or x.shape != (data.N, 3)
            or not np.isfinite(x).all()
            or np.abs(x).max() > 300
        ):
            raise ValueError("Missing or invalid measured position")
        states.append(np.rint(x * 100).astype("<i2"))
    if len(states) != meta["frames"]:
        raise ValueError("Truncated atomic frames")
    delta = np.diff(np.stack(states).astype(np.int32), axis=0)
    width = 1 if np.abs(delta).max() <= 127 else 2
    if np.abs(delta).max() > 32767:
        raise ValueError("Out-of-range displacement")
    return dict(initial=pack(states[0]), delta=pack(delta.astype(f"<i{width}")), width=width)


def measurements(meta, r):
    """The 0.25 ps states and the 0.5 ps decisions share a clock. Keep their meanings distinct."""
    m = meta
    method = m.get("method", "instant")
    h = m["step_fs"] * 0.001
    k = m["steps_per_block"]
    load = m["load_pn_nm"]
    if (
        m["stage"] != "drive"
        or method not in MODES
        or not load
        or h * k != 0.25
        or m["interval_ps"] != 0.5
        or m["frames"] not in (37, 145)
        or not math.isclose(m["pitch_ps"], 36.0)
        or any(len(a) != m["samples"] or not np.isfinite(a).all() for a in r.values())
        or m["samples"] != 1 + k * (m["frames"] - 1)
    ):
        raise ValueError("Select one 9 or 36 ps drive")
    ck.same(r["time_ps"], h * np.arange(m["samples"]), 1e-11, "timing")
    w = math.copysign(d.PITCH / m["pitch_ps"], load)
    every = 2 * k
    ends = r["drive_rad_ps"][::every] / w
    averages = np.r_[1.0, np.diff(r["drive_rad"][::every]) / (0.5 * w)]
    signal = ends if method == "instant" else averages
    levels = np.clip(m["bias"] + m["gain"] * (1 - signal), 0, m["limit"])
    ck.same(
        r["command_ev"] * d.TORQUE / load,
        levels[np.arange(m["samples"]) // every],
        1e-8,
        "feedback",
    )
    frames = []
    # Decimate the curves at 0.005 ps with no filtering. The motor readings
    # and the displayed atom states always fall on stored samples.
    stride = k // 50
    if stride * 50 != k:
        raise ValueError("Expected 50 equal display samples per quarter ps")
    curves = {}
    for shaft in ("drive", "output"):
        curves[shaft] = (
            np.column_stack([r[shaft + part + "_rad_ps"][::stride] / w for part in ("", "_rim")])
            .round(5)
            .tolist()
        )
    for i in range(m["frames"]):
        t = i * k
        stopped = t == m["samples"] - 1
        pairs = [p[i * 50] for p in curves.values()]
        frames.append(
            dict(
                time=i * 0.25,
                command=None if stopped else round(float(levels[i // 2]), 6),
                reading=None if stopped else round(float(signal[i // 2]), 6),
                next=i % 2 == 0 and not stopped,
                mesh=round(float(r["mesh_nn"][t]), 6),
                load=round(float(r["load_ev"][t]), 7),
                travel=[
                    round(float((r[key + "_rad"][t] - r[key + "_rad"][0]) / d.PITCH), 6)
                    for key in ("drive", "output")
                ],
                rates=pairs,
            )
        )
    counts = []
    for shaft in curves:
        end = r[shaft + "_rad_ps"][:-1:every]
        rim = r[shaft + "_rim_rad_ps"][:-1:every]
        counts.append(int(np.count_nonzero(end * rim < 0)))
    return dict(
        frames=frames,
        curves=list(curves.values()),
        opposed=counts,
        target=w,
        method=method,
        clipped=int(sum(v < 1e-10 or v >= m["limit"] - 1e-10 for v in levels[:-1])),
    )


def render(meta, table, frames, trace, pin):
    if not re.fullmatch("[a-f0-9]{64}", pin):
        raise ValueError("Expected the source manifest pin")
    stored = measurements(meta, trace)
    payload = dict(
        atoms=pack(sites(table)), xyz=motion(frames, meta), record=meta, pin=pin, **stored
    )
    body = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return (
        TEMPLATE.read_text()
        .replace("__CREDIT__", html.escape(CREDIT.read_text()))
        .replace("__DATA__", body)
    )


def export(root, pin, name, out):
    import pyarrow as pa

    db = Snapshot(root, sha256=pin)
    s = pa.Table.from_batches(list(db.batches("sites", "train")))
    result = render(
        data.find(db, name), s, data.read_frames(db, name), data.read_trace(db, name), pin
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as handle:
        handle.write(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--run", default="p59-refined-forward")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    export(args.folder, args.sha256, args.run, args.out)
