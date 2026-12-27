"""Continue the moving-atom controller and compare two causal speed readings."""

from __future__ import annotations

import argparse
import fcntl
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import bevel_launch as base
import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint, save

SETTINGS = Path("configs/bevel-pitch.json")
PIN = "d3d27a2c2056db265a8a38135c7209df1a9ce90a396a395c3b6e0de4f5867e65"
ROOT = Path("runs/bevel-pitch")


@dataclass(frozen=True)
class Branch:
    source: base.Job
    method: str
    blocks: int

    @property
    def start(self):
        return self.source.blocks if self.method == "instant" else 0

    @property
    def name(self):
        return f"{self.source.name}-{self.method}"


def conditions():
    cfg = base.settings()
    spec = base.read(SETTINGS)
    if digest(SETTINGS) != PIN or spec["source"] != base.PIN:
        raise ValueError("Unexpected parent launch")
    if (
        spec["duration_ps"] != cfg["duty"]["pitch_ps"]
        or spec["checkpoint_ps"] != cfg["duty"]["checkpoint_ps"]
        or spec["command_ps"] != cfg["shared"]["interval_ps"]
        or spec["command_ps"] != 2 * spec["checkpoint_ps"]
    ):
        raise ValueError("Unexpected feedback timing")
    blocks = base.launch.count(spec["duration_ps"], spec["checkpoint_ps"])
    jobs = [
        Branch(j, a, blocks)
        for j in base.schedule(cfg)
        if j.program == spec["program"]
        and j.load in spec["load_pn_nm"]
        and j.preparation in spec["preparations"]
        for a in spec["method"]
    ]
    if len({j.name for j in jobs}) != 8 or any(
        4 * j.source.blocks != j.blocks or j.source.seed for j in jobs
    ):
        raise ValueError("Expected eight unheated trajectories")
    parent = fingerprint(base.spec(cfg))
    meta = dict(
        protocol=PIN, script=digest(Path(__file__)), source=parent, jobs=[asdict(j) for j in jobs]
    )
    return cfg, parent, meta, jobs


def path(root, branch, k):
    return root / branch.name / f"{k:03d}.json"


def decision(system, state, earlier):
    if state.step == 0 or state.step % system.stride != 0:
        raise ValueError("Averaging requires a complete interval")
    speed = (state.angle[0] - earlier) / (system.stride * system.dt)
    return float(system.drive.command(system.trial, system.dt * state.step, speed))


def recover(cfg, original, job, tag, *, native):
    """Walk the parent chain including step zero. Every block is content-addressed."""
    j = job.source
    system, initial, prev, build = base.start(cfg, original, j, tag, native=native)
    if j.count * 2 != system.stride:
        raise ValueError("Changed controller stride")
    state = None
    for k in range(job.start + 1):
        p = base.block_path(original, j, k)
        info, key, arrays = base.get(p)
        header = dict(plan=tag, job=asdict(j), build=build, block=k, previous=prev)
        state = validate(system, j, k, header, info, arrays, initial)
        prev = key
    return system, state, prev, build


def validate(system, j, k, expected, info, arrays, initial):
    if info != {**expected, "state": info["state"], "reload_error": info["reload_error"]}:
        raise ValueError("Wrong trajectory or previous state")
    state = base.unpack(info, arrays)
    r = arrays["trace"]
    earlier = info["reload_error"]
    if (
        state.step != k * j.count
        or not np.isclose(state.initial, initial.initial, atol=1.0e-9, rtol=0)
        or r.shape != (j.count if k else 1, len(base.launch.COLUMNS))
        or not np.allclose(system.row(state), r[-1], atol=1.0e-8, rtol=1.0e-11)
        or (k == 0 and earlier is not None)
        or k
        and (len(earlier) != 2 or not all(0 <= v <= 2.0e-6 for v in earlier))
    ):
        raise ValueError("Invalid step or energy reference")
    return state


def overlap(original, job, k, state, trace):
    """Both branches are identical up to and including the first complete interval."""
    if job.method != "average" or k > 2:
        return
    doc, _, old = base.get(base.block_path(original, job.source, k))
    cols = base.launch.COLUMNS
    z = old["trace"]
    # The new command at t=0.5 will first affect the following impulse.
    got = trace.copy()
    if k == 2:
        got[-1, cols.index("command_ev")] = z[-1, cols.index("command_ev")]
    if (
        not np.array_equal(z, got)
        or any(
            not np.array_equal(old[n], getattr(state, n)) for n in ("x", "v", "f", "rate", "angle")
        )
        or state.step != doc["state"]["step"]
    ):
        raise ValueError("Different motion before the first decision")


def run(cfg, original, root, job, parent, key, limit, reserve):
    system, state, previous, build = recover(cfg, original, job, parent, native=True)
    initial = state
    angle = float(state.angle[0])
    count = 0
    for k in range(job.start + 1, job.blocks + 1):
        p = path(root, job, k)
        header = dict(plan=key, job=asdict(job), build=build, block=k, previous=previous)
        if not p.exists():
            if shutil.disk_usage(root).free < reserve * 1.0e9 + 20.0e6:
                raise ValueError("Insufficient disk reserve")
            trace, err = base.integrate(cfg, system, job.source, state, k)
            if job.method == "average" and k % 2 == 0:
                state.command = decision(system, state, angle)
                trace[-1] = system.row(state)
            overlap(original, job, k, state, trace)
            base.save_state(p, dict(header, reload_error=err), state, trace)
            count += 1
            print(job.name, k, job.blocks, f"{state.step * system.dt:.3f} ps", flush=True)
        doc, previous, arrays = base.get(p)
        state = validate(system, job.source, k, header, doc, arrays, initial)
        system.check(state, spinning=True)
        if not np.array_equal(system.row(state), arrays["trace"][-1]):
            raise ValueError("Native reload changed a stored observable")
        if k % 2 == 0:
            if job.method == "average" and state.command != decision(system, state, angle):
                raise ValueError("Changed speed estimate")
            angle = float(state.angle[0])
        if limit and count >= limit:
            break


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--original", type=Path, default=base.ROOT)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--name")
    cli.add_argument("--preparation", choices=("refined", "coarse"))
    cli.add_argument("--limit", type=int)
    cli.add_argument("--reserve-gb", type=float, default=10.0)
    cli.add_argument("--list", action="store_true")
    a = cli.parse_args()
    cfg, tag, meta, jobs = conditions()
    jobs = [
        j
        for j in jobs
        if (not a.name or j.name == a.name)
        and (not a.preparation or j.source.preparation == a.preparation)
    ]
    if (
        not jobs
        or a.limit is not None
        and (len(jobs) != 1 or not 1 <= a.limit <= 144)
        or not 0 <= a.reserve_gb <= 1.0e5
    ):
        cli.error("No such branch or invalid limit")
    if a.list:
        for job in jobs:
            print(job.name, (job.blocks - job.start) * job.source.count)
        return
    if a.root.resolve() == a.original.resolve():
        cli.error("Use separate folders for the original and continuation")
    a.root.mkdir(parents=True, exist_ok=True)
    with (a.root / ".schedule").open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        save(a.root / "run.json", meta)
    for job in jobs:
        with base.claim(a.root / job.name) as ours:
            if ours:
                run(cfg, a.original, a.root, job, tag, fingerprint(meta), a.limit, a.reserve_gb)


if __name__ == "__main__":
    main()
