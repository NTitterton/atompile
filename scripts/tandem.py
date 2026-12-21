"""Compare single and staggered tracks with the same first-track placement and output load."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import tandem
from nanollm.gears.beam import recover
from nanollm.gears.tandem import Mount, composition, evaluate
from nanollm.posttrain.moving_arena import MovingBrief

CONDITIONS = {
    "nominal": {},
    "fast": {"pitch_ps": 18},
    "overload": {"load_pn_nm": 1820},
    "fast_overload": {"pitch_ps": 18, "load_pn_nm": 1820},
}


def paired_grid():
    for i in range(11):
        for axial in (-4, 0, 4):
            mount = Mount(79.0 + i / 4, axial, 0)
            yield mount
            yield Mount(mount.span, axial, 0, -axial, 0.5)


def key(mount):
    return "_".join(str(v) for v in asdict(mount).values())


def experiment(plan, mounts, cases, folder, workers, *, pitches, dt):
    pair = recover()
    b = MovingBrief(**plan["brief"])
    fixed = dict(
        source=pair.report["source_sha256"],
        model=digest(Path(tandem.__file__)),
        code=digest(Path(__file__)),
        plan=plan,
        conditions=cases,
        pitches=pitches,
        dt=dt,
        placements=[asdict(m) for m in mounts],
    )
    if len(set(mounts)) != len(mounts):
        raise ValueError("Duplicate placement")
    identity = folder / "recipe.json"
    if identity.exists() and json.loads(identity.read_bytes()) != fixed:
        raise ValueError("Changed screen")
    atomic_json(identity, fixed)
    signature = digest(identity)

    def one(m):
        path = folder / (key(m) + ".json")
        if path.exists():
            out = json.loads(path.read_bytes())
            if out["signature"] != signature or out["placement"] != asdict(m):
                raise ValueError("Wrong input")
            return out
        trials = {k: evaluate(pair.mesh, m, b, v, pitches=pitches, dt=dt) for k, v in cases.items()}
        scores = np.asarray([v["utility"] for v in trials.values()])
        record = dict(
            placement=asdict(m),
            cost=composition(pair.mesh, m),
            signature=signature,
            cases=trials,
            admissible=sum(t["admissible"] for t in trials.values()),
            completed=sum(t["status"] == "completed" for t in trials.values()),
            utility=float(0.25 * scores[0] + 0.25 * scores.mean() + 0.5 * scores.min()),
        )
        atomic_json(path, record)
        print(
            path.name,
            record["completed"],
            record["admissible"],
            round(record["utility"], 4),
            flush=True,
        )
        return record

    with ThreadPoolExecutor(max_workers=workers) as jobs:
        out = list(jobs.map(one, mounts))
    summaries = {}
    for number in (1, 2):
        subset = [r for r in out if r["cost"]["tracks"] == number]
        if subset:
            best = max(subset, key=lambda r: r["utility"])
            stats = dict(
                count=len(subset),
                runs=len(subset) * len(cases),
                average_utility=float(np.mean([r["utility"] for r in subset])),
                fully_admissible=sum(r["admissible"] == len(cases) for r in subset),
                completed=sum(r["completed"] for r in subset),
                admissible=sum(r["admissible"] for r in subset),
                best=best["placement"],
                best_utility=best["utility"],
            )
            summaries[str(number)] = stats
            print(number, stats, flush=True)
    atomic_json(folder / "summary.json", dict(recipe=signature, tracks=summaries))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage", choices=("screen", "panel"))
    args.add_argument("--out", type=Path, default=Path(".local/tandem"))
    args.add_argument("--config", type=Path, default=Path("configs/beam.json"))
    args.add_argument("--workers", type=int, default=2)
    a = args.parse_args()
    cfg = json.loads(a.config.read_bytes())
    if a.stage == "screen":
        experiment(
            cfg, list(paired_grid()), CONDITIONS, a.out / "screen", a.workers, pitches=2, dt=0.02
        )
    else:
        prior = json.loads((a.out / "screen" / "summary.json").read_bytes())
        if prior["recipe"] != digest(a.out / "screen" / "recipe.json"):
            raise ValueError("Stale screen")
        best = [Mount(**s["best"]) for s in prior["tracks"].values()]
        experiment(
            cfg,
            best,
            cfg["cases"],
            a.out / "panel",
            a.workers,
            pitches=cfg["pitches"],
            dt=cfg["dt_ps"],
        )
