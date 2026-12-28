"""Create a portable comparison of measured gear motion and minimum clearance."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.parts import rotate
from nanollm.rival import clearance, steady

from . import drive_replay as live
from . import tooth_rows as rows

TEMPLATE = Path(__file__).with_name("two_drives.html")
MARK = "__PAIR_MOTION__"


def encode(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def observation(folder, drive, case, row, coordinates, z, split, bonds):
    result = row["result"]
    sample = row["inspection"]
    failures = result["failures" if drive == "torque" else "failed"]
    out = dict(status=result["status"], failures=failures, passed=result["admissible"])
    if sample is None:
        if result["status"] != "unseated" or result["admissible"]:
            raise ValueError("Missing seated motion")
        return out
    filename = f"{drive}-{case}.npz"
    file = folder / filename
    if filename != sample["file"] or digest(file) != sample["sha256"]:
        raise ValueError("Changed launch samples")
    with np.load(file, allow_pickle=False) as data:
        trace, steps = data["motion"], data["steps"]
    if (
        trace.shape != (len(steps), len(live.COLUMNS))
        or steps.shape != (sample["frames"],)
        or steps[0] != 0
        or steps[-1] != result["steps"]
        or np.any(np.diff(steps) <= 0)
        or not np.isfinite(trace).all()
        or not np.allclose(trace[:, 0], steps * result["dt_ps"], atol=1e-8, rtol=0)
    ):
        raise ValueError("Missing or out-of-order samples")
    closest, peak, phase = (
        int(np.flatnonzero(steps == sample[k]).item()) for k in ("closest", "largest", "phase")
    )
    if (
        trace[closest, 5] != trace[:, 5].min()
        or trace[closest, 5] != result["min_r_over_sigma"]
        or trace[peak, 6] != trace[:, 6].max()
        or not math.isclose(trace[peak, 6], result["peak_reaction_nn"], abs_tol=1e-10)
        or abs(trace[phase, 4]) != result["peak_phase_teeth"]
    ):
        raise ValueError("Incomplete extrema in the displayed series")
    pose = trace[closest]
    xyz = np.vstack(
        (
            rotate(coordinates[:split], pose[1]),
            rotate(coordinates[split:], pose[2])
            + [result["span_angstrom"], 0.0, result["axial_angstrom"]],
        )
    )
    pair = sample["pair"]
    local = clearance.neighborhood(pair, xyz, z, split, bonds)
    if not math.isclose(
        min(pair["distance_angstrom"] / pair["sigma_angstrom"], 3),
        min(result["min_r_over_sigma"], 3),
        abs_tol=1e-10,
    ):
        raise ValueError("Inconsistent nearest contact")
    return dict(
        **out,
        motion=encode(trace, "<f4"),
        ended=result["elapsed_ps"],
        gap=result["min_r_over_sigma"],
        reaction=result["peak_reaction_nn"],
        load=result["load_work_ev"],
        supply=result["positive_work_ev"] + max(0.0, -result["delta_energy_ev"]),
        efficiency=result["delivery_fraction"],
        speed=result.get("throughput"),
        late=result.get("late_throughput"),
        phase=result["peak_phase_teeth"],
        contact=dict(
            **local,
            distance=pair["distance_angstrom"],
            sigma=pair["sigma_angstrom"],
            time=float(pose[0]),
            peak_time=float(trace[peak, 0]),
        ),
    )


def payload(folder, report):
    file = folder / "rotors.npz"
    g = report["geometry"]
    if (
        report["version"] != "nanollm-two-drives-v1"
        or tuple(report["columns"]) != live.COLUMNS
        or digest(file) != g["sha256"]
    ):
        raise ValueError("Unexpected motion format or geometry")
    with np.load(file, allow_pickle=False) as data:
        split = int(data["driver_count"].item())
        z, xyz, bonds = data["atomic_numbers"], data["local_angstrom"], data["bonds"]
    if (
        len(z) != g["sites"]
        or xyz.shape != (len(z), 3)
        or not np.isfinite(xyz).all()
        or not 0 < split == g["driver_sites"] < len(z)
        or not np.isin(z, [1, 6]).all()
    ):
        raise ValueError("Inconsistent atom arrays")
    cases = {}
    for drive in rows.DRIVES:
        cases[drive] = {
            k: observation(folder, drive, k, report["runs"][drive][k], xyz, z, split, bonds)
            for k in steady.CASES
        }
        if sum(x["passed"] for x in cases[drive].values()) != report["passed"][drive]:
            raise ValueError("Incorrect pass count")
    return dict(
        split=split,
        z=encode(z, "u1"),
        xyz=encode(xyz, "<f4"),
        span=g["span_angstrom"],
        axial=g["axial_angstrom"],
        mode=report["mode"],
        machine=report["request"]["machine"],
        operating=report["request"]["installation"],
        counts=report["passed"],
        cases=cases,
    )


def write(folder, report, dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh replay")
    info = json.dumps(payload(folder, report), separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    raw = TEMPLATE.read_text()
    if raw.count(MARK) != 1:
        raise ValueError("Expected one set of embedded measurements")
    with dest.open("x") as out:
        out.write(raw.replace(MARK, info))
