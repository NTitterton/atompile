"""Replay the locked launches, saving every controller input and between-reading extremum."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import starting_results as measurements

from atompile.fetch import atomic_json, digest
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

study = measurements.study
gv = study.gv
ROOT = Path("runs/governor-trace")
REPORTS = Path("reports")
NAMES = (
    *gv.COLUMNS,
    "net_input_ev",
    "positive_input_ev",
    "min_phase_teeth",
    "max_phase_teeth",
    "min_clearance",
    "peak_driver_nn",
    "peak_follower_nn",
    "peak_phase_tick",
    "first_over_tick",
    "over_count",
    "excursions",
)


def reduce_trace(t, m):
    """Boundary states and the following interval. No action leaves the last sample."""
    n = m["steps"]
    width = gv.Governor(**m["controller"]).stride(m["dt_ps"], n)
    intervals = n // width

    def windows(a):
        # Each step ends at exactly one sample. Include the starting state separately.
        return a[1:].reshape(intervals, width)

    if (
        t.shape != (n + 1, len(gv.COLUMNS))
        or not np.isfinite(t).all()
        or intervals != m["readings"]
        or intervals * width != n
        or t[-1, -1] != 0
    ):
        raise ValueError("Unexpected trajectory size or terminal action")
    x = t[::width]
    if not np.all(t[:-1, -1].reshape(intervals, width) == x[:-1, -1, None]):
        raise ValueError("Controller changed between readings")
    bias = m["bias_torque_pn_nm"] / EV_TO_PN_NM
    step = bias * (t[:-1, -1] / m["gain"]) * np.diff(t[:, 1])
    input_work = step.reshape(intervals, width).sum(1)
    cost = np.maximum(step, 0).reshape(intervals, width).sum(1)
    fx, fy, fz = t[:, 7:10].T
    support = m["spring_ev_a2"] * t[:, 14] + m["damping_ev_ps_a2"] * t[:, 15]
    transverse = fy**2 + fz**2
    driver = np.sqrt(fx**2 + transverse) * EV_PER_ANGSTROM_TO_NN
    follower = np.sqrt(support**2 + transverse) * EV_PER_ANGSTROM_TO_NN
    phase = t[:, 13]
    if abs(phase[0]) > 0.30:
        raise ValueError("Already over phase limit on engagement")
    after = windows(phase)
    violation = abs(phase) > 0.30
    over = windows(violation)
    first = np.where(over.any(-1), over.argmax(-1) + 1, -1)
    onset = (~violation[:-1] & violation[1:]).reshape(intervals, width)
    peak = abs(after).argmax(-1) + 1

    def tail(v, last=0.0):
        return np.r_[v, float(last)]

    result = np.column_stack(
        (
            x,
            tail(input_work),
            tail(cost),
            tail(after.min(-1), phase[-1]),
            tail(after.max(-1), phase[-1]),
            tail(windows(t[:, 12]).min(-1), t[-1, 12]),
            tail(windows(driver).max(-1), driver[-1]),
            tail(windows(follower).max(-1), follower[-1]),
            tail(peak),
            tail(first, -1),
            tail(over.sum(-1)),
            tail(onset.sum(-1)),
        )
    )
    if result.shape != (intervals + 1, len(NAMES)) or not np.isfinite(result).all():
        raise ValueError("Bad controller samples")
    return result


def check_episode(values, m):
    """Verify the saved path against the original full-resolution measurements."""
    n = m["readings"]
    width = m["steps"] // n
    if (
        values.shape != (n + 1, len(NAMES))
        or values.dtype != np.float64
        or not np.isfinite(values).all()
    ):
        raise ValueError("Wrong trace")
    x = dict(zip(NAMES, values.T, strict=True))
    ctrl = gv.Governor(**m["controller"])
    rate = m["target_driver_rad_ps"]
    actions = x["next_gain"][:-1]
    expected = ctrl.read(
        x["driver_rad_ps"][:-1] / rate, x["follower_rad_ps"][:-1] / (-rate * m["ratio"]), m["gain"]
    )
    phase = x["phase_teeth"]
    lo, hi = x["min_phase_teeth"], x["max_phase_teeth"]
    fine = x["time_ps"][:-1]
    over, first = x["over_count"][:-1], x["first_over_tick"][:-1]
    peak = x["peak_phase_tick"][:-1]
    onset = x["excursions"][:-1]
    if (
        gv.signature(actions) != m["action_sha256"]
        or not np.allclose(expected, actions, rtol=0, atol=5e-13)
        or x["next_gain"][-1] != 0
        or not np.allclose(fine, np.arange(n) * ctrl.interval_ps, rtol=0, atol=1e-11)
        or x["time_ps"][-1] != m["elapsed_ps"]
        or (hi < lo).any()
        or (phase[1:] < lo[:-1]).any()
        or (phase[1:] > hi[:-1]).any()
        or not np.array_equal((hi[:-1] > 0.3) | (lo[:-1] < -0.3), over > 0)
        or not np.array_equal(over == 0, first == -1)
        or np.any((first != -1) & ((first <= 0) | (first > width)))
        or np.any(
            (peak < 1) | (peak > width) | (over < 0) | (over > width) | (onset < 0) | (onset > over)
        )
        or any((v != v.round()).any() for v in (first, peak, onset, over))
        or (np.diff(x["load_work_ev"]) < 0).any()
        or (np.diff(x["mount_heat_ev"]) < 0).any()
        or np.any(x["positive_input_ev"] < np.maximum(x["net_input_ev"], 0) - 1e-12)
    ):
        raise ValueError("Invalid actions, chronology or phase extrema")
    transverse = x["fy_ev_a"][0] ** 2 + x["fz_ev_a"][0] ** 2
    start = max(abs(phase[0]), abs(lo.min()), abs(hi.max()))

    def force(name, initial):
        return max(x[name].max(), math.sqrt(initial**2 + transverse) * EV_PER_ANGSTROM_TO_NN)

    driver = force("peak_driver_nn", x["fx_ev_a"][0])
    follower = force("peak_follower_nn", 0)
    for key, value in (
        ("peak_phase_teeth", start),
        ("min_r_over_sigma", min(x["min_r_over_sigma"][0], x["min_clearance"].min())),
        ("peak_reaction_nn", max(driver, follower)),
        ("peak_driver_nn", driver),
        ("peak_follower_nn", follower),
        ("final_driver_rad_ps", x["driver_rad_ps"][-1]),
        ("final_follower_rad_ps", x["follower_rad_ps"][-1]),
        ("load_work_ev", x["load_work_ev"][-1]),
        ("mount_heat_ev", x["mount_heat_ev"][-1]),
        ("positive_work_ev", x["positive_input_ev"].sum()),
        ("net_work_ev", x["net_input_ev"].sum()),
    ):
        if not math.isclose(m[key], value, rel_tol=1e-11, abs_tol=1e-11):
            raise ValueError(f"Different {key}")
    return x


def inputs(reports):
    measurements.verify(reports)
    return json.loads(gzip.decompress((reports / measurements.ARCHIVE).read_bytes()))


def motion(bench, job, entry):
    # Restore this speed and the original seating without changing the controller.
    mesh, whole, _, _, _ = bench.machine(job[1][2])
    m = entry["run"]
    result, trace = study.switch_speed(mesh, dict(m, cold=not m["cold"]))
    if trace is None or dict(run=result, **study.initial(whole, result, trace)) != entry:
        raise ValueError("Full motion differs from the frozen launch. Check the solver and CPU.")
    return reduce_trace(trace, result)


def paths(records):
    for job, row in zip(study.tasks(study.settings()), records["rows"], strict=True):
        for entry in row["starts"]:
            key = study.fingerprint(dict(contract=study.contract(job), cold=entry["run"]["cold"]))
            yield key, job, entry


def run(root, reports, snapshot, verify):
    records = inputs(reports)
    if records["plan"] != study.protocol(study.settings()):
        raise ValueError("Original solver build required")
    token = study.fingerprint(
        dict(source=digest(reports / measurements.REPORT), extractor=digest(Path(__file__)))
    )
    here = root / token
    print(token, flush=True)
    bench = None if verify else study.base.drive.fw.Bench(snapshot, study.settings()["snapshot"])
    rows = {}
    scheduled = sorted(
        paths(records), key=lambda j: (j[2]["run"]["dt_ps"], j[2]["run"]["request"]["loads"][0])
    )
    for k, job, row in scheduled:
        path = here / (k + ".npy")
        if not path.exists() and not verify:
            here.mkdir(parents=True, exist_ok=True)
            data = motion(bench, job, row)
            check_episode(data, row["run"])
            with tempfile.TemporaryDirectory(dir=here) as tmp:
                scratch = Path(tmp) / "measurements.npy"
                np.save(scratch, data, allow_pickle=False)
                scratch.rename(path)
        check_episode(np.load(path, allow_pickle=False), row["run"])
        rows[k] = digest(path)
        print(len(rows), "of", len(scheduled), k, flush=True)
    manifest = dict(context=token, columns=list(NAMES), files=rows)
    path = here / "traces.json"
    if not path.exists() and not verify:
        atomic_json(path, manifest)
    if study.base.read(path) != manifest:
        raise ValueError("Different recorded samples")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--reports", type=Path, default=REPORTS)
    p.add_argument("--snapshot", type=Path, default=study.fb.SNAPSHOT)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.out, a.reports, a.snapshot, a.verify)
