"""Make an offline view of the 144 controlled 4:1 launches, using only the public tables."""

from __future__ import annotations

import argparse
import base64
import json
import math
from itertools import product
from pathlib import Path

import check_governor as referee
import governor_rims as rims
import numpy as np
import phase_sector

from atompile.fetch import digest
from nanollm.transmission.governor_data import Library

TEMPLATE = Path(__file__).with_suffix(".html")
VIEW = Path("examples/large/governor.html")
BLOCK = 12
WINDOW = 64
STEP = 10000


def phases(array):
    """Round to a display grid, keeping the side of either phase limit exact."""
    p = np.asarray(array)
    if not np.isfinite(p).all() or (abs(p) > 1).any():
        raise ValueError("Expected signed phase in teeth")
    mag = np.rint(abs(p) * STEP)
    boundary = round(0.3 * STEP)
    mag = np.where(abs(p) > 0.3, np.maximum(mag, boundary + 1), np.minimum(mag, boundary))
    return (np.sign(p) * mag).astype("<i2")


def pack(x):
    data = np.asarray(x)
    if not np.isfinite(data).all() or np.min(data) < -32768 or np.max(data) > 32767:
        raise ValueError("Outside display range")
    return base64.b64encode(data.astype("<i2").tobytes()).decode()


def encode(run, geometry):
    q, s, y = run.info, run.state, run.interval
    if len(run) != 4800 or referee.check(run) != q["admissible"]:
        raise ValueError("Failed independent measurement audit")
    event = q["first_ps"] if q["first_ps"] is not None else q["peak_ps"]
    start = min(max(0, math.floor(event) - WINDOW // 2), len(run) - WINDOW)
    span = slice(start, start + WINDOW)
    # Include the starting state of each bin, plus every endpoint up to its right edge.
    phase = s["phase_teeth"]
    lo = np.minimum(phase[:-1], y["min_phase_teeth"])
    hi = np.maximum(phase[:-1], y["max_phase_teeth"])
    envelope = phases(
        np.column_stack((lo.reshape(-1, BLOCK).min(-1), hi.reshape(-1, BLOCK).max(-1)))
    )
    if (abs(envelope) > int(0.3 * STEP)).any() != (q["first_ps"] is not None):
        raise ValueError("Display missed an excursion")
    detail = np.column_stack(
        (
            phases(phase[span]),
            phases(phase[start + 1 : start + WINDOW + 1]),
            phases(lo[span]),
            phases(hi[span]),
            np.rint(run.speeds()[span, 0] * 10000),
            np.rint(run.action[span] * 10000),
            y["over_count"][span],
        )
    )
    return dict(
        poses=geometry.samples(q, s, span, pack),
        peak_angle=phase_sector.observation(run)["peak"]["pitch"],
        slot=q["index"],
        sign=1 if q["load_pn_nm"] > 0 else -1,
        seat=q["seating"],
        speed=q["speed"],
        dt=round(1000 * q["dt_ps"]),
        span=q["span_angstrom"],
        axial=q["axial_angstrom"],
        scale=q["contact_scale"],
        clock=q["clock"],
        key=q["id"],
        passed=q["admissible"],
        failures=q["failures"].split(),
        delivery=q["delivery"],
        load=q["load_work_ev"],
        support=q["peak_reaction_nn"],
        first=q["first_ps"],
        peak=q["signed_peak_teeth"],
        at=q["peak_ps"],
        duration=q["over_ps"],
        count=q["excursions"],
        unseen=q["unseen"],
        start=start,
        envelope=pack(envelope),
        detail=pack(detail),
    )


def content(data, sha, geometry=None):
    expected = set(product(range(9), (-1, 1), ("free", "loaded"), ("at-rest", "moving"), (5, 10)))
    seen = {(x["slot"], x["sign"], x["seat"], x["speed"], x["dt"]) for x in data}
    if len(seen) != len(data) or seen != expected:
        raise ValueError("Need all 144 unique combinations")
    record = dict(data=data, sha256=sha, block=BLOCK, window=WINDOW, scale=STEP, geometry=geometry)
    return page(record)


def page(record):
    code = TEMPLATE.read_text()
    if code.count("__GOVERNOR__") != 1:
        raise ValueError("Changed data slot")
    raw = json.dumps(record, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return code.replace("__GOVERNOR__", raw)


def view(folder, sha):
    store = Library(folder, sha256=sha)
    geometry = rims.Rims(rims.gg.Assembly(folder, sha256=sha).bodies)
    return content(
        [encode(store[q["id"]], geometry) for q in store.episodes()], sha, geometry.pack(pack)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, default=VIEW)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    output = view(a.folder, a.sha256)
    if not a.verify:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x", encoding="utf8") as f:
            f.write(output)
    if a.out.read_text() != output:
        raise ValueError("Different launch viewer")
    print(digest(a.out), a.out.stat().st_size)
