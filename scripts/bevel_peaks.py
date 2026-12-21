"""Recover the exact mesh peak in each of 129 archived launches for compliance tests."""

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import bevel_play as play
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import contact, dynamics, geometry, service, shafts, study
from nanollm.gears.tournament import fingerprint

PIN = "8c69a8e90b3d7cb38a7fd2af037c4b921661654a48562716768b044ac69ad988"
CONFIG = Path("configs/bevel-flex.json")
REPORT = Path("reports/bevel-peaks.json")
RUNS = Path("runs/bevel-peaks")


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different relaxation plan")
    cfg = play.sim.read(CONFIG)
    if (
        cfg["protocol"] != study.PIN
        or digest(Path("reports/bevel-selection.json")) != cfg["selection"]
        or any(
            digest(Path(f"reports/bevel-{name}.json.gz")) != key
            for name, key in cfg["archives"].items()
        )
    ):
        raise ValueError("Different speed test")
    return cfg, study.settings()


def agenda(cfg, base):
    spec = cfg["poses"]
    extra = spec["extra"]
    for name in (spec["stage"], extra["stage"]):
        rows, _, _ = play.records(name, base)
        by_key = {
            (r["index"], r["case"], int(np.sign(r["trial"]["load"]))): r
            for r in rows
            if r["trial"]["dt"] == spec["dt_ps"]
        }
        if name == extra["stage"]:
            yield name, by_key[extra["index"], extra["case"], extra["direction"]]
            continue
        for case in range(spec["cases"]):
            for direction in spec["directions"]:
                for index in spec["source"]:
                    yield name, by_key[index, case, direction]


def design(base, case, index):
    setup = study.conditions(base, "testing")[case]
    return study.candidate(base, study.designs(base)[index], setup)


def key(stage, row):
    return dict(
        stage=stage,
        case=row["case"],
        direction=int(np.sign(row["trial"]["load"])),
        source=row["index"],
        record=fingerprint(row),
    )


def peak(base, stage, row, support):
    d = design(base, row["case"], row["index"])
    trial = dynamics.Run(**row["trial"])
    run = dynamics.solve(d, trial, support)
    got = dict(
        index=row["index"],
        case=row["case"],
        **service.grade(dynamics.summarize(run), base["gates"]),
    )
    if not play.same(got, row):
        raise ValueError("Could not reproduce recorded launch")
    trace = run.trace
    i = int(np.argmax(np.linalg.norm(trace[:, 9:12], axis=1)))
    t, alpha, beta, rate = trace[i, :4]
    return dict(
        key=key(stage, row),
        step=i,
        ps=float(t),
        alpha=float(alpha),
        beta=float(beta),
        omega_a=float(trial.omega * (min(1.0, t / trial.pitch_ps) if trial.cold else 1.0)),
        omega_b=float(rate),
        force_nn=(trace[i, 9:12] * dynamics.NN).tolist(),
        observed=fingerprint(got),
        trace_samples=len(trace),
    )


def check(base, stage, row, frame):
    j = frame["step"]
    d = design(base, row["case"], row["index"])
    trial = dynamics.Run(**row["trial"])
    if (
        frame["key"] != key(stage, row)
        or asdict(d) != row["design"]
        or type(j) is not int
        or not 0 <= j <= row["steps"]
        or frame["trace_samples"] != row["steps"] + 1
        or not np.isclose(frame["ps"], j * row["dt_ps"], rtol=0, atol=1e-8)
    ):
        raise ValueError("Wrong launch or frame")
    t = frame["ps"]
    q = min(1.0, t / trial.pitch_ps) if trial.cold else 1.0
    delta = t - (q - 0.5 * q * q) * trial.pitch_ps if trial.cold else t
    np.testing.assert_allclose(
        frame["alpha"], trial.start * geometry.PITCH + trial.omega * delta, atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(frame["omega_a"], q * trial.omega, atol=1e-12, rtol=0)
    oracle = contact.oracle(geometry.assembly(), d.mount, frame["alpha"], frame["beta"])
    np.testing.assert_allclose(frame["force_nn"], oracle[1:4] * dynamics.NN, rtol=1e-7, atol=2e-7)
    np.testing.assert_allclose(
        np.linalg.norm(frame["force_nn"]), row["peak_nn"]["mesh"], rtol=1e-7, atol=2e-7
    )
    if not np.isfinite(frame["omega_b"]):
        raise ValueError("Missing speed")


def plan(tasks):
    if len(tasks) != 129:
        raise ValueError("Incomplete peak panel")
    return dict(
        config=PIN,
        command=digest(Path(__file__)),
        count=len(tasks),
        order=fingerprint([key(*task) for task in tasks]),
    )


def review(base, tasks):
    report = play.sim.read(REPORT)
    frames = report["peaks"]
    if (
        report["plan"] != dict(plan(tasks), build=report["plan"]["build"])
        or fingerprint(frames) != report["sha256"]
    ):
        raise ValueError("Different measurements")
    for task, frame in zip(tasks, frames, strict=True):
        check(base, *task, frame)
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--workers", type=int, choices=range(1, 9))
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--read", action="store_true")
    a = p.parse_args()
    cfg, base = settings()
    tasks = list(agenda(cfg, base))
    if a.read:
        print("Verified", len(review(base, tasks)), "peak contacts", digest(REPORT))
        return
    spec = dict(plan(tasks), build=play.sim.build())
    root = RUNS / fingerprint(spec)
    print(root, len(tasks), "launches", flush=True)
    if not (a.verify or a.workers):
        return
    root.mkdir(parents=True, exist_ok=True)
    if a.verify and len(list(root.glob("*.json"))) != len(tasks):
        raise ValueError("Incomplete or surplus peak files")
    if a.workers:
        support = shafts.load()
        contact.library()
        geometry.assembly()

    def work(i):
        target = root / f"{i:03d}.json"
        with target.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if a.verify:
                    raise
                return
            task = tasks[i]
            if not target.exists() and a.workers:
                item = peak(base, *task, support)
                check(base, *task, item)
                atomic_json(target, item)
                print(i + 1, len(tasks), item["step"], flush=True)
            result = play.sim.read(target)
            check(base, *task, result)
            return result

    if a.verify:
        frames = [work(i) for i in range(len(tasks))]
        obj = dict(plan=spec, sha256=fingerprint(frames), peaks=frames)
        if not REPORT.exists():
            atomic_json(REPORT, obj)
        if play.sim.read(REPORT) != obj:
            raise ValueError("Archive changed")
        print("Checked", len(frames), digest(REPORT))
    else:
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(work, range(len(tasks))))


if __name__ == "__main__":
    main()
