"""Choose torque, spring and damping for the frozen four-to-one B geometry."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import flywheel as fw
import flywheel_convergence as fine
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import parts, transfer
from nanollm.gears.tournament import fingerprint
from nanollm.transmission import coupled

PLAN = Path(__file__).resolve().parents[1] / "configs/drive-support.json"
RUNS = Path("runs/drive-support")


@dataclass(frozen=True)
class Trial(fw.Trial):
    def request(self):
        point = fw.Trial.request(replace(self, dt=0.005))
        return fine.Duration(**dict(asdict(point), dt_ps=self.dt))


def configuration():
    d = json.loads(PLAN.read_bytes())
    if (d["fixture"], d["wheel"], d["support_limit_nn"]) != ("B", "S32", 8):
        raise ValueError("Wrong drive")
    return d


def mesh(cfg):
    axes = cfg["grid"]
    return list(product(axes["stiffness_n_m"], axes["damping_ratio"], axes["gain"]))


def familiar(cfg):
    selected = [t for t in fw.comparison() if t.name == "B" and t.wheel == "S32" and t.dt == 0.02]
    if [t.setup for t in selected] != list(range(9)):
        raise ValueError("Wrong calibration conditions")
    return [replace(t, dt=cfg["calibration"]["dt_ps"]) for t in selected]


def fresh(cfg):
    rng = np.random.default_rng(cfg["seed"])
    for _ in range(cfg["evaluation"]["blocks"]):
        for slot in range(1, 9):
            yield Trial(
                "B",
                fw.CASES["B"],
                "S32",
                setup=slot,
                start=2 * int(rng.integers(4)) + 1,
                dx=round(float(rng.uniform(-0.25, 0.25)), 6),
                dz=round(float(rng.uniform(-0.9, 0.9)), 6),
                scale=round(float(rng.uniform(0.99, 1.01)), 6),
            )


def schedules(cfg, phase, choices=None):
    if phase == "calibration":
        for setting in mesh(cfg):
            for i, base in enumerate(familiar(cfg)):
                yield setting, i, replace(base, design=replace(base.design, gain=setting[2]))
        return
    if phase not in ("evaluation", "duration") or not choices:
        raise ValueError("Missing selection")
    frames = dict(enumerate(fresh(cfg), start=1))
    if phase == "duration":
        frames = {0: Trial("B", fw.CASES["B"], "S32"), 1: frames[1], 5: frames[5], 7: frames[7]}
    settings = cfg[phase]
    names = settings.get("choices", list(choices))
    arms = list(dict.fromkeys(tuple(choices[k]) for k in names))
    for step in settings["steps_ps"]:
        for i, t in frames.items():
            for setting in arms:
                yield (
                    setting,
                    i,
                    replace(
                        t,
                        design=replace(t.design, gain=setting[2]),
                        dt=step,
                        pitches=settings["pitches"],
                    ),
                )


def value(r):
    if not r["admissible"]:
        return 0.0
    return r["delivery_fraction"]


def ranking(scores):
    if len(scores) != 9 or not all(math.isfinite(x) and 0 <= x <= 1.0100001 for x in scores):
        raise ValueError("Invalid calibration rewards")
    worst = sorted(range(9), key=scores.__getitem__)[:3]
    average = math.fsum(scores) / 9
    adversary = math.fsum(scores[k] for k in worst) / 3
    return dict(mean=average, worst=worst, adversary=adversary, robust=(average + adversary) / 2)


def select(cfg, matrix):
    grid = mesh(cfg)
    if set(grid) != set(matrix) or len(grid) != 45:
        raise ValueError("Incomplete support menu")
    report = [dict(setting=list(s), **ranking(matrix[s])) for s in grid]

    def best(objective):
        def key(r):
            k, z, g = r["setting"]
            return r[objective], r["mean"], -g, -k, -z

        return max(report, key=key)["setting"]

    challenged = best("robust")
    original = cfg["original"]
    picks = dict(
        robust=challenged,
        original=original,
        mean=best("mean"),
        gain_only=[*original[:2], challenged[2]],
        support_only=[*challenged[:2], original[2]],
    )
    return picks, report


def context(cfg):
    files = [
        Path(p)
        for p in (
            __file__,
            fw.__file__,
            fw.probe.__file__,
            fine.__file__,
            coupled.__file__,
            Path(__file__).with_name("reducer_turns.py"),
            Path(coupled.__file__).with_suffix(".c"),
            coupled.LIBRARY,
            parts.LIBRARY,
        )
    ]
    return dict(
        config=fingerprint(cfg),
        sources={p.name: digest(p) for p in files},
        simulator=transfer.source_hashes(),
    )


def schedule_record(task):
    setting, i, t = task
    return dict(setting=list(setting), index=i, trial=asdict(t))


def measure(bench, task):
    setting, _, t = task
    stiffness, zeta, gain = setting
    active, whole, gap, mount, q = bench.machine(t)
    n = len(whole.driver.atoms) + len(whole.follower.atoms)
    if n != 198230 or q.support_nn != 8 or gain != t.design.gain or gap <= 10.71:
        raise ValueError("Wrong assembly")
    m, trace = coupled.run(
        active,
        mount,
        q,
        stiffness=stiffness,
        zeta=zeta,
        pitches=t.pitches,
        gain=gain,
        cold=t.condition == "reverse",
        record=t.pitches == 96,
    )
    record = dict(
        **schedule_record(task),
        condition=t.condition,
        axial_gap=gap,
        atoms=n,
        passive_sites=63886,
        run=m,
    )
    if trace is not None and m["status"] == "completed":
        record["peaks"] = fine.peaks(whole, trace, m)
    return record


def store(path, obj):
    if not path.exists():
        atomic_json(path, obj)
    if path.is_symlink() or json.loads(path.read_bytes()) != obj:
        raise ValueError(f"Different record at {path}")


def decision(cfg, folder):
    report = folder / "calibration.json"
    data = json.loads(report.read_bytes())
    matrix = {s: [] for s in mesh(cfg)}
    if data["config"] != fingerprint(cfg):
        raise ValueError("Different calibration")
    for job, record in zip(schedules(cfg, "calibration"), data["rows"], strict=True):
        if any(record[k] != v for k, v in schedule_record(job).items()):
            raise ValueError("Incorrect fixture order")
        matrix[job[0]].append(value(record["run"]))
    choices, summary = select(cfg, matrix)
    return dict(
        config=fingerprint(cfg), calibration=digest(report), choices=choices, ranking=summary
    )


def run(args):
    cfg = configuration()
    phase = args.phase
    selected = None
    locked = None
    folder = args.output
    if phase != "calibration":
        selection = decision(cfg, folder)
        path = folder / "selection.json"
        if json.loads(path.read_bytes()) != selection:
            raise ValueError("Changed selection")
        locked = digest(path)
        selected = selection["choices"]
    plan = list(schedules(cfg, phase, selected))
    ctx = context(cfg)
    metadata = dict(phase=phase, **ctx, lock=locked, jobs=[schedule_record(t) for t in plan])
    token = fingerprint(metadata)
    root = folder / "records" / token
    store(root / "plan.json", metadata)
    print("Plan", token, len(plan), "measurements", flush=True)
    bench = fw.Bench(args.snapshot, cfg["snapshot"])

    def trial(item):
        j, task = item
        path = root / f"{j:04d}.json"
        if not path.exists():
            if args.verify:
                raise ValueError("Missing record")
            row = measure(bench, task)
            atomic_json(path, dict(plan=token, record=row, sha256=fingerprint(row)))
        data = json.loads(path.read_bytes())
        row = data["record"]
        if (
            data["plan"] != token
            or data["sha256"] != fingerprint(row)
            or any(row[k] != v for k, v in schedule_record(task).items())
        ):
            raise ValueError("Mismatched measurement")
        return row

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(trial, enumerate(plan)):
            results.append(row)
            if len(results) % 10 == 0 or len(results) == len(plan):
                print(
                    phase,
                    len(results),
                    "of",
                    len(plan),
                    sum(x["run"]["admissible"] for x in results),
                    "passes",
                    flush=True,
                )
    store(folder / (phase + ".json"), dict(**ctx, lock=locked, plan=token, rows=results))
    if phase == "calibration":
        selected = decision(cfg, folder)
        store(folder / "selection.json", selected)
        print("Locked", selected["choices"], digest(folder / "selection.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibration", "evaluation", "duration"))
    p.add_argument("--snapshot", type=Path, default=Path("artifacts/snapshots/v1/atompile"))
    p.add_argument("--output", type=Path, default=RUNS)
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.output.resolve().is_relative_to(a.snapshot.resolve()):
        p.error("Keep the run separate from source data")
    run(a)
