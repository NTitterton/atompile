"""Replayable geometry policy rounds, equal-budget control arms and independent trials."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile.fetch import atomic_json, digest

from . import beam, carve, league, tandem
from .parts import Mesh


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def version(config):
    names = (
        "carve.py",
        "league.py",
        "tournament.py",
        "beam.py",
        "parts.py",
        "kinetic.py",
        "tandem.py",
        "dynamics.py",
        "contact.c",
        "trajectory.c",
        "_contact.so",
        "_trajectory.so",
    )
    root = Path(__file__).parent
    return dict(plan=config, source={f: digest(root / f) for f in names}, numpy=np.__version__)


def save(path, record):
    if path.exists():
        if json.loads(path.read_bytes()) != record:
            raise ValueError(f"Changed experiment or result at {path}")
    else:
        atomic_json(path, record)


class Arena:
    def __init__(self, cfg):
        self.source = beam.recover()
        if self.source.report["source_sha256"] != cfg["source"]:
            raise ValueError("Unexpected rotor archive")
        self.a, self.rejected_a = carve.catalog(self.source.mesh.driver)
        self.b, self.rejected_b = carve.catalog(self.source.mesh.follower)
        if self.a.keys() != self.b.keys():
            raise ValueError("Asymmetric edit language")
        self.codes = sorted(self.a)
        self.cfg = cfg
        self.brief = SimpleNamespace(**cfg["duty"])
        self.driver = lru_cache(maxsize=512)(self._driver)

    def describe(self):
        return {
            name: {
                "accepted": {str(i): v.manifest() for i, v in choices.items()},
                "rejected": {str(i): v for i, v in rejected.items()},
            }
            for name, choices, rejected in (
                ("driver", self.a, self.rejected_a),
                ("follower", self.b, self.rejected_b),
            )
        }

    def _driver(self, a, k):
        rotor = self.a[a].part
        return beam.reorient(rotor, k * rotor.period) if k else rotor

    def trial(self, job):
        program, condition, stage, refine = job
        a, b, span, axial, clock = program
        start = condition["start"]
        group = self.cfg[stage]
        mesh = Mesh(self.driver(a, start), self.b[b].part)
        # Preserve tooth registration while changing which two teeth are initially engaged.
        mount = tandem.Mount(span, axial, (clock - start) % mesh.follower.teeth)
        return tandem.evaluate(
            mesh,
            mount,
            self.brief,
            condition,
            pitches=group["pitches"],
            dt=group["dt"] * (0.5 if refine else 1),
        )


def execute(folder, name, identity, work, threads, arena):
    path = folder / name
    expected = fingerprint(dict(identity=identity, work=work))
    if path.exists():
        record = json.loads(path.read_bytes())
        values = record["metrics"]
        if (
            record["arguments"] != expected
            or len(values) != len(work)
            or record["sha256"] != fingerprint(values)
        ):
            raise ValueError(f"Corrupt experiment at {path}")
        return values
    t0 = time.monotonic()
    metrics = list(threads.map(arena.trial, work))
    record = dict(
        arguments=expected,
        sha256=fingerprint(metrics),
        metrics=metrics,
        elapsed=time.monotonic() - t0,
    )
    atomic_json(path, record)
    return metrics


def ranked(table):
    return sorted(table, key=lambda v: (-v["utility"], v["program"]))


def training(arena, arm, folder, identity, jobs):
    cfg, plan = arena.cfg, arena.cfg["training"]
    quality = defaultdict(list)
    curves = {}
    for seed in plan["seeds"]:
        policy = league.Policy(cfg, arena.codes, arm)
        curve = []
        for epoch in range(plan["rounds"]):
            moves, ids = policy.propose(seed, epoch)
            cases = league.challenges(cfg, "training", seed=seed, epoch=epoch)
            work = [
                (move, case, "training", False)
                for i, move in enumerate(moves)
                for case in cases[i // 2]
            ]
            file = f"train-{seed}-{epoch:03d}.json"
            metrics = execute(folder, file, identity, work, jobs, arena)
            n = len(cases[0])
            score = [league.utility(metrics[i * n : (i + 1) * n]) for i in range(len(moves))]
            for move, value in zip(moves, score, strict=True):
                quality[tuple(move)].append(value)
            advantage = policy.feedback(ids, score, epoch + 1)
            summary = dict(
                epoch=epoch + 1,
                file=file,
                digest=digest(folder / file),
                proposals=moves,
                score=score,
                returns=advantage.tolist(),
                policies=[p.tolist() for p in policy.probabilities()],
                average=float(np.mean(score)),
                physical_runs=len(work),
                passes=sum(x["admissible"] for x in metrics),
            )
            curve.append(summary)
            print(
                arm,
                seed,
                epoch + 1,
                "utility",
                round(summary["average"], 3),
                "passes",
                summary["passes"],
                len(work),
                flush=True,
            )
        curves[str(seed)] = curve
    table = ranked(
        [
            dict(program=list(key), utility=float(np.mean(values)), proposals=len(values))
            for key, values in quality.items()
        ]
    )
    save(folder / "training.json", dict(identity=identity, records=table, curves=curves))
    return table


def qualify(arena, stage, folder, identity, jobs, ranking):
    conditions = league.challenges(arena.cfg, stage)
    n = arena.cfg[stage]["count"]
    if len(ranking) < n:
        raise ValueError("Insufficient distinct programs")
    results = []
    for index, entry in enumerate(ranking[:n]):
        program = entry["program"]
        tasks = [(program, c, stage, False) for c in conditions]
        file = f"{stage}-{index:03d}.json"
        metrics = execute(folder, file, identity, tasks, jobs, arena)
        row = dict(
            program=program, file=file, digest=digest(folder / file), **league.summarize(metrics)
        )
        results.append(row)
        print(folder.name, stage, index + 1, "passes", row["admissible"], len(metrics), flush=True)
    rows = ranked(results)
    save(folder / f"{stage}.json", dict(identity=identity, conditions=conditions, records=rows))
    return rows


def lock(root, cfg, signature):
    selected = {}
    for arm in cfg["arms"]:
        folder = root / arm
        report = folder / "selection.json"
        rec = json.loads(report.read_bytes())
        if rec["identity"] != [signature, arm] or len(rec["records"]) != cfg["selection"]["count"]:
            raise ValueError("Bad arm or candidate count")
        if rec["conditions"] != league.challenges(cfg, "selection"):
            raise ValueError("Wrong comparison conditions")
        for result in rec["records"]:
            path = folder / result["file"]
            if result["digest"] != digest(path):
                raise ValueError("Changed candidate")
            values = json.loads(path.read_bytes())["metrics"]
            if result["utility"] != league.utility(values):
                raise ValueError("Bad utility")
        best = ranked(rec["records"])[0]
        selected[arm] = dict(
            program=best["program"], selection=digest(report), utility=best["utility"]
        )
    decision = dict(signature=signature, selected=selected)
    save(root / "locked.json", decision)
    return decision


def evaluate(arena, folder, jobs, decision):
    cfg = arena.cfg
    source = arena.source
    selections = {key: v["program"] for key, v in decision["selected"].items()}
    for key, move in list(selections.items()):
        if key.startswith("trim_"):
            selections[key + "_uncut"] = [0, 0, *move[2:]]
    selections.update(
        original=[0, 0, source.span, source.axial, source.clock],
        center=[0, 0, 79.25, 0, 0],
        short_oracle=[0, 0, 80.25, 4, 0],
    )
    identity = digest(folder / "locked.json")
    conditions = league.challenges(cfg, "evaluation")
    small = conditions[: cfg["evaluation"]["refine_count"]]
    results = {}
    for key, move in selections.items():
        metrics = execute(
            folder,
            "holdout-" + key + ".json",
            identity,
            [(move, c, "evaluation", False) for c in conditions],
            jobs,
            arena,
        )
        finer = execute(
            folder,
            "refined-" + key + ".json",
            identity,
            [(move, c, "evaluation", True) for c in small],
            jobs,
            arena,
        )
        diff = [
            dict(
                state_equal=x["status"] == y["status"],
                pass_equal=x["admissible"] == y["admissible"],
                utility_change=y["utility"] - x["utility"],
            )
            for x, y in zip(metrics[: len(small)], finer, strict=True)
        ]
        results[key] = dict(
            program=move,
            summary=league.summarize(metrics),
            measurements=metrics,
            half_step=finer,
            discrepancy=diff,
        )
        print("evaluation", key, move, results[key]["summary"], flush=True)
    save(folder / "results.json", dict(lock=identity, conditions=conditions, results=results))


def run(args):
    cfg = json.loads(args.config.read_bytes())
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    if not 1 <= args.workers <= 12:
        raise ValueError("Invalid number of workers")
    save(root / "recipe.json", version(cfg))
    arena = Arena(cfg)
    save(root / "actions.json", arena.describe())
    signature = digest(root / "recipe.json")
    with ThreadPoolExecutor(args.workers) as threads:
        if args.stage in ("training", "all"):
            for arm in cfg["arms"]:
                folder = root / arm
                folder.mkdir(exist_ok=True)
                training(arena, arm, folder, [signature, arm], threads)
        if args.stage in ("selection", "all"):
            for arm in cfg["arms"]:
                folder = root / arm
                existing = json.loads((folder / "training.json").read_bytes())
                if existing["identity"] != [signature, arm]:
                    raise ValueError("Wrong experiment")
                table = existing["records"]
                for stage in ("qualification", "selection"):
                    table = qualify(arena, stage, folder, [signature, arm], threads, table)
            lock(root, cfg, signature)
        if args.stage in ("evaluation", "all"):
            if not (root / "locked.json").exists():
                raise ValueError("Select before evaluating")
            evaluate(arena, root, threads, lock(root, cfg, signature))
