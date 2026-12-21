"""Relax fixed-angle bevel contacts, one cold start and 32 matched installations."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import os
from dataclasses import asdict
from itertools import product
from pathlib import Path

import bevel_peaks as peaks
import numpy as np
import scipy

from atompile.fetch import atomic_json, digest
from nanollm import lammps
from nanollm.bevel import elastic
from nanollm.gears import stationary
from nanollm.gears.tournament import fingerprint

read = peaks.play.sim.read
REPORT = Path("reports/bevel-flex-runs.json.gz")
RUNS = Path("runs/bevel-flex")


def jobs(cfg, frames):
    plan = cfg["replay"]
    for n, frame in enumerate(frames):
        for index, mode in product(plan["designs"], plan["supports"]):
            yield dict(peak=n, index=index, mode=mode, angles=fingerprint(frame))


def plan(cfg, frames):
    order = list(jobs(cfg, frames))
    if len(order) != 774 or cfg["potential"] != lammps.POTENTIAL_SHA256:
        raise ValueError("Unexpected relaxation grid or field")
    return dict(
        config=peaks.PIN,
        peaks=digest(peaks.REPORT),
        count=len(order),
        order=fingerprint(order),
        source={
            f.name: digest(f)
            for f in (Path(__file__), *(Path(m.__file__) for m in (elastic, stationary, lammps)))
        },
    )


def build():
    lammps.Simulator.local()
    return dict(peaks.play.sim.build(), scipy=scipy.__version__, library=digest(stationary.SHARED))


def prepare(base, frame, index):
    design = peaks.design(base, frame["key"]["case"], index)
    x = design.positions(frame["alpha"], frame["beta"])
    return design, x


def initial(cfg, base, task, frame):
    design, x = prepare(base, frame, task["index"])
    check = elastic.inspect(x, cfg["replay"]["min_r_over_sigma"])
    if task["index"] == frame["key"]["source"]:
        np.testing.assert_allclose(
            check["links"]["mesh"]["lj_nn"], frame["force_nn"], atol=2e-7, rtol=1.0e-7
        )
    return dict(job=task, pose=frame["key"], design=asdict(design), initial=check), design, x


def audit(cfg, record, d, expected, stats, arrays):
    """Recompute every observable from the saved arrays without loading a native library."""
    if record["initial"]["excluded"]:
        if stats is not None or arrays.keys() != {"start"}:
            raise ValueError("Expected a skipped pose")
        if not np.allclose(arrays["start"], expected, atol=2e-9, rtol=0):
            raise ValueError("Different excluded pose")
        return dict(record, excluded=["initial_" + k for k in record["initial"]["excluded"]])
    if arrays.keys() != {"start", "force", "relaxed", "final_force", "history"}:
        raise ValueError("Wrong replay arrays")
    x = arrays["start"]
    y = arrays["relaxed"]
    fixed = elastic.restraints(record["job"]["mode"])
    f, g, h = arrays["force"], arrays["final_force"], arrays["history"]
    sol = stats["solver"]
    settings = cfg["solver"]
    if (
        not np.allclose(x, expected, atol=2e-9, rtol=0)
        or not np.array_equal(x[fixed], y[fixed])
        or any(not np.isfinite(v).all() for v in arrays.values())
        or h.shape != (sol["evaluations"], 2)
        or not 0 <= sol["iterations"] <= settings["max_iterations"]
        or sol["target_fnorm_ev_a"] != settings["force_norm_ev_per_angstrom"]
        or sol["converged"] != (sol["residual_fnorm_ev_a"] <= sol["target_fnorm_ev_a"])
    ):
        raise ValueError("Different start, movement, solver or convergence")
    for a, b in (
        (stats["energy_ev"], h[0, 0]),
        (h[:, 0].min(), stats["final_ev"]),
        (stats["energy_ev"] - stats["final_ev"], sol["energy_drop_ev"]),
        (np.linalg.norm(f[~fixed]), sol["initial_norm_ev_a"]),
        (np.linalg.norm(g[~fixed]), sol["residual_fnorm_ev_a"]),
        (h[h[:, 0].argmin(), 1], sol["residual_fnorm_ev_a"]),
    ):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=1e-12)
    final = elastic.inspect(y, cfg["replay"]["min_r_over_sigma"])
    start = elastic.reaction(x, f, d, record["initial"])
    end = elastic.reaction(y, g, d, final)
    failures = ["final_" + k for k in final["excluded"]]
    if not sol["converged"]:
        failures.append("unconverged")
    if stats["repeat"]["force_error_ev_a"] > 2e-6 or stats["repeat"]["energy_error_ev"] > 2e-6:
        failures.append("recheck")
    if max(start["imbalance_nn"], end["imbalance_nn"]) > 1e-6:
        failures.append("balance")
    if any(max(r["lj_error_nn"].values()) > 1e-5 for r in (start, end)):
        failures.append("independent_force")
    return dict(
        record,
        excluded=failures,
        solver=stats,
        final=final,
        rigid=start,
        settled=end,
        movement=elastic.distortion(x, y, d),
    )


def calculate(cfg, base, task, frame):
    raw, d, x = initial(cfg, base, task, frame)
    if raw["initial"]["excluded"]:
        stats = None
        fields = dict(start=x)
    else:
        stats, fields = elastic.solve(x, task["mode"], cfg)
    return audit(cfg, raw, d, x, stats, fields), fields


def replay(cfg, base, frame, task, record, arrays):
    raw, d, x = initial(cfg, base, task, frame)
    actual = audit(cfg, raw, d, x, record.get("solver"), arrays)
    return actual


def load_pair(out, tag):
    data = read(out)
    file = out.with_suffix(".npz")
    if (
        data["context"] != tag
        or file.is_symlink()
        or data["array_hash"] != digest(file)
        or fingerprint(data["row"]) != data["checksum"]
    ):
        raise ValueError("Incomplete pose")
    with np.load(file, allow_pickle=False) as f:
        fields = dict(f)
    return data, fields


def measure(cfg, base, frames, tasks, root, tag, limit=None):
    """Use one process per LAMMPS instance. Checkpoints include a full array digest."""
    total = 0
    root.mkdir(parents=True, exist_ok=True)
    for i, task in enumerate(tasks):
        out = root / f"{i:04d}.json"
        with out.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if out.exists():
                if read(out)["context"] != tag:
                    raise ValueError("Different pose plan")
                continue
            row, fields = calculate(cfg, base, task, frames[task["peak"]])
            tmp = out.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, **fields)
            path = out.with_suffix(".npz")
            tmp.replace(path)
            data = dict(context=tag, row=row, checksum=fingerprint(row), array_hash=digest(path))
            atomic_json(out, data)
            total += 1
            print(i + 1, len(tasks), task["mode"], row["excluded"], flush=True)
            if limit and total >= limit:
                break


def verify(cfg, base, frames, tasks, root, spec):
    tag = fingerprint(spec)
    if any(len(list(root.glob("*." + suffix))) != len(tasks) for suffix in ("json", "npz")):
        raise ValueError("Expected all positions, forces and reports")
    rows = []
    for i, task in enumerate(tasks):
        data, fields = load_pair(root / f"{i:04d}.json", tag)
        frame = frames[task["peak"]]
        actual = replay(cfg, base, frame, task, data["row"], fields)
        if not peaks.play.same(actual, data["row"]):
            raise ValueError(f"Different derived values in pose {i}")
        rows.append(dict(row=data["row"], array_hash=data["array_hash"]))
        if (i + 1) % 100 == 0:
            print("checked", i + 1, flush=True)
    content = dict(plan=spec, context=tag, records=rows, sha256=fingerprint(rows))
    if not REPORT.exists():
        peaks.play.sim.put(REPORT, content)
    if archive(cfg, frames) != content:
        raise ValueError("Unexpected archive")
    print(REPORT, digest(REPORT), flush=True)


def archive(cfg, frames):
    import json

    with gzip.open(REPORT) as f:
        book = json.load(f)
    if (
        book["plan"] != dict(plan(cfg, frames), build=book["plan"]["build"])
        or book["context"] != fingerprint(book["plan"])
        or fingerprint(book["records"]) != book["sha256"]
    ):
        raise ValueError("Changed experiment or poses")
    for task, item in zip(jobs(cfg, frames), book["records"], strict=True):
        row = item["row"]
        if (
            row["job"] != task
            or row["pose"] != frames[task["peak"]]["key"]
            or ("settled" in row) == bool(row["initial"]["excluded"])
        ):
            raise ValueError("Unexpected pose")
    return book


def inputs():
    cfg, base = peaks.settings()
    frames = peaks.review(base, list(peaks.agenda(cfg, base)))
    return cfg, base, frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--measure", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--read", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.limit is not None and (not a.measure or a.limit < 1):
        p.error("Use a positive limit with --measure")
    cfg, base, frames = inputs()
    if a.read:
        print("Verified", len(archive(cfg, frames)["records"]), digest(REPORT))
        return
    tasks = list(jobs(cfg, frames))
    spec = dict(plan(cfg, frames), build=build())
    tag = fingerprint(spec)
    root = RUNS / tag
    print(root, len(tasks), "poses", flush=True)
    if a.measure:
        measure(cfg, base, frames, tasks, root, tag, a.limit)
    elif a.verify:
        verify(cfg, base, frames, tasks, root, spec)


if __name__ == "__main__":
    main()
