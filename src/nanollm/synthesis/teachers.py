"""Resumable short-run simulator outputs for supervised assembly proposals."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import tournament
from nanollm.gears.parts import REFERENCE

from . import space
from .space import Domain, Request, windows


def load(path):
    return json.loads(path.read_bytes())


def provenance(cfg):
    return dict(
        **tournament.version(cfg),
        slots=digest(Path(space.__file__)),
        recipe=digest(Path(__file__)),
        reference=digest(REFERENCE),
    )


def persist(path, record):
    if path.exists():
        if load(path) != record:
            raise ValueError("Changed experiment")
    else:
        atomic_json(path, record)


def query(cfg, domain, pair, index, window, workers, folder, recipe):
    path = folder / pair / f"sample-{index:04d}.json"
    program = domain.competitors(cfg, window, index)
    setup = cfg["supervision"]
    problem = Request(window, setup["support"][0], setup["goals"][0])
    design = [list(row) for row in program]
    args = dict(source=recipe, request=problem.record(), programs=design)
    if path.is_file():
        row = load(path)
        results = row["outcomes"]
        if row["inputs"] != args or row["digest"] != tournament.fingerprint(results):
            raise ValueError("Modified supervision data")
    else:
        tasks = [(problem, move, {}, setup["pitches"], setup["dt"]) for move in program]
        results = list(workers.map(domain.measure, tasks))
    if len(results) != len(program) or len(program) != len(set(program)):
        raise ValueError("Incomplete competition")
    for r in results:
        if (
            not -1 <= r["utility"] <= 1.000001
            or space.rerate(r, problem.support, problem.goal) != r
        ):
            raise ValueError("Mismatched warm-start reward")
    if not path.is_file():
        atomic_json(
            path, dict(inputs=args, outcomes=results, digest=tournament.fingerprint(results))
        )
    return dict(
        path=str(path.relative_to(folder)),
        sha256=digest(path),
        count=len(program),
        steps=sum(r["steps"] for r in results),
        completed=sum(r["status"] == "completed" for r in results),
    )


def teach(cfg, folder, *, pairs=None, jobs=3, limit=None):
    if not 1 <= jobs <= 10 or cfg["version"] != "assembly-v1":
        raise ValueError("Unknown scenario or invalid thread count")
    domain = Domain()
    pairs = cfg["training_pairs"] if pairs is None else pairs
    if not pairs or not set(pairs) <= set(cfg["training_pairs"]) or len(pairs) != len(set(pairs)):
        raise ValueError("Not a training pair")
    if limit is not None and not 0 < limit <= cfg["supervision"]["windows_per_pair"]:
        raise ValueError("Invalid limit")
    file = folder / "recipe.json"
    persist(file, provenance(cfg))
    signature = digest(file)
    with ThreadPoolExecutor(jobs) as workers:
        for pair in pairs:
            cases = windows(cfg, "supervision", pair)
            reports = []
            for index, w in enumerate(cases[:limit]):
                reports.append(query(cfg, domain, pair, index, w, workers, folder, signature))
                if (index + 1) % 8 == 0 or index == 0:
                    print(
                        pair,
                        index + 1,
                        len(cases),
                        "completed",
                        sum(r["completed"] for r in reports),
                        "of",
                        sum(r["count"] for r in reports),
                        flush=True,
                    )
            if len(reports) == len(cases):
                persist(folder / pair / "manifest.json", dict(source=signature, records=reports))


def read_competitions(cfg, domain, folder):
    """Replay every proposal from the seed and re-check the exact physics input digests."""
    expected = provenance(cfg)
    on_disk = load(folder / "recipe.json")
    # Releasing data from another platform is allowed. Native binary hashes and
    # NumPy version stay in the original receipt, with all Python/C sources pinned.
    for item in (on_disk, expected):
        item.pop("numpy")
        for k in ("_contact.so", "_trajectory.so"):
            item["source"].pop(k)
    if on_disk != expected:
        raise ValueError("Teacher inputs or simulator changed")
    signature = digest(folder / "recipe.json")
    for pair in cfg["training_pairs"]:
        manifest = load(folder / pair / "manifest.json")
        if manifest["source"] != signature:
            raise ValueError("Wrong configuration")
        for i, (window, receipt) in enumerate(
            zip(windows(cfg, "supervision", pair), manifest["records"], strict=True)
        ):
            path = folder / pair / f"sample-{i:04d}.json"
            if (
                receipt["path"] != str(path.relative_to(folder))
                or digest(path) != receipt["sha256"]
            ):
                raise ValueError("Incorrect or damaged supervision file")
            src = load(path)
            row = src["inputs"]
            ref = domain.competitors(cfg, window, i)
            observations = src["outcomes"]
            if (
                row["programs"] != [list(m) for m in ref]
                or row["source"] != signature
                or row["request"]["window"] != asdict(window)
                or src["digest"] != tournament.fingerprint(observations)
                or len(ref) != len(observations)
                or len(ref) != receipt["count"]
            ):
                raise ValueError("Inconsistent nominal competition")
            yield window, ref, observations


def winners(cfg, window, programs, measurements):
    for allowed in cfg["supervision"]["support"]:
        for goal in cfg["supervision"]["goals"]:
            spec = Request(window, allowed, goal)
            outcomes = [space.rerate(r, allowed, goal) for r in measurements]
            # Stable tie break in generation order. Keep failures in the distribution.
            best = int(np.argmax([r["utility"] for r in outcomes]))
            yield spec, programs[best], outcomes[best], outcomes[0]
