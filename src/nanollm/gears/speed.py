"""Explore the full set of symmetric surface-row combinations at higher speeds."""

from __future__ import annotations

import itertools
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile.fetch import digest

from . import beam, carve, mount_game, tournament


def kinds(mask):
    if type(mask) is not int or not 0 <= mask < 2 ** len(carve.TYPES):
        raise ValueError("Shape must be a bit mask of available surface rows")
    return tuple(k for i, k in enumerate(carve.TYPES) if mask & (1 << i))


def catalog(part):
    """Enumerate in increasing mask order, collapsing identical removals and cap graphs."""
    graph = carve.neighbors(part)
    sites = carve.identify(part, *graph)
    by_key = {}
    shapes = {}
    rejected = Counter()
    for mask in range(1 << len(carve.TYPES)):
        try:
            item = carve.cut(part, graph, sites, kinds(mask))
        except carve.Reject as err:
            rejected[str(err)] += 1
            continue
        key = item.removed.tobytes()
        if key in by_key:
            other = shapes[by_key[key]]
            if not np.array_equal(item.caps, other.caps) or not np.array_equal(
                item.part.bonds, other.part.bonds
            ):
                raise ValueError("Equivalent removals left different graphs")
            rejected["duplicate"] += 1
            continue
        shapes[mask] = item
        by_key[key] = mask
    prior, _ = carve.catalog(part)
    mapping = {i: by_key[v.removed.tobytes()] for i, v in prior.items()}
    if len(set(mapping.values())) != len(prior):
        raise ValueError("Lost an original variant")
    return shapes, mapping, dict(rejected)


class FullArena(tournament.Arena):
    def __init__(self, cfg):
        self.source = beam.recover()
        if self.source.report["source_sha256"] != cfg["source"]:
            raise ValueError("Unexpected rotor archive")
        self.a, left, self.rejected_a = catalog(self.source.mesh.driver)
        self.b, right, self.rejected_b = catalog(self.source.mesh.follower)
        if left != right or self.a.keys() != self.b.keys():
            raise ValueError("Mismatched edit libraries")
        self.original = left
        self.codes = sorted(self.a)
        self.cfg = cfg
        self.brief = SimpleNamespace(**cfg["duty"])
        self.driver = lru_cache(maxsize=512)(self._driver)

    def convert(self, program):
        a, b, *mount = program
        return [self.original[a], self.original[b], *mount]

    def archive(self):
        return dict(
            names=list(carve.TYPES),
            original={str(i): j for i, j in self.original.items()},
            driver={str(i): v.manifest() for i, v in self.a.items()},
            follower={str(i): v.manifest() for i, v in self.b.items()},
            driver_rejections=self.rejected_a,
            follower_rejections=self.rejected_b,
        )


def cases(settings, bounds):
    """Each load sees each speed once. Cover the four training teeth per load in random order."""
    rng = np.random.default_rng(settings["seed"])
    out = []
    if len(settings["pitch"]) != 4:
        raise ValueError("Use four pitch times")
    for load in settings["load"]:
        starts = rng.permutation([0, 2, 4, 6])
        cold = int(rng.integers(4))
        for i, pitch in enumerate(settings["pitch"]):
            out.append(
                dict(
                    start=int(starts[i]),
                    load_pn_nm=load,
                    pitch_ps=pitch,
                    cold=i == cold,
                    span_delta=round(float(rng.uniform(-bounds["span"], bounds["span"])), 6),
                    axial_delta=round(float(rng.uniform(-bounds["axial"], bounds["axial"])), 6),
                    scale=round(float(rng.uniform(1 - bounds["scale"], 1 + bounds["scale"])), 6),
                )
            )
    return out


def substitutions(codes, anchor):
    a, b, *mount = anchor
    if a not in codes or b not in codes or len(set(codes)) != len(codes):
        raise ValueError("Unknown or duplicate masks")
    return (
        [anchor]
        + [[i, b, *mount] for i in codes if i != a]
        + [[a, i, *mount] for i in codes if i != b]
    )


def summarize(measurements):
    credits = [mount_game.credit(r) for r in measurements]
    return dict(
        passes=sum(int(r["admissible"]) for r in measurements),
        completed=sum(int(r["status"] == "completed") for r in measurements),
        credit=float(np.mean(credits)),
        utility=float(np.mean([r["utility"] for r in measurements])),
        credit_by_speed=np.mean(np.reshape(credits, (-1, 4)), axis=0).tolist(),
    )


def compatible(first, second):
    """Only allow roundoff differences in derived floating-point summaries."""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(
            compatible(v, second[k]) for k, v in first.items()
        )
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(
            compatible(x, y) for x, y in zip(first, second, strict=True)
        )
    if isinstance(first, float) and isinstance(second, float):
        return bool(np.isclose(first, second, rtol=1e-12, atol=1e-12))
    return type(first) is type(second) and first == second


def check(path, record, *, verify):
    if not verify:
        tournament.save(path, record)
    elif not compatible(record, mount_game.read(path)):
        raise ValueError(f"Changed record at {path}")


def survey(folder, plan, workers, *, verify=False):
    version = "speed-v1"
    if plan["version"] != version:
        raise ValueError("Different speed study")
    env = FullArena(plan)
    cfg = plan["survey"]
    programs = substitutions(env.codes, env.convert(plan["anchor"]))
    trials = cases(cfg, plan["variation"])
    spec = folder / "recipe.json"
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    current = tournament.version(plan)
    if verify:
        locked = mount_game.read(spec)["environment"]
        for name in ("_trajectory.so", "_contact.so"):
            current["source"][name] = locked["source"][name]
        current["numpy"] = locked["numpy"]
    record = dict(
        environment=current,
        catalog=env.archive(),
        programs=programs,
        cases=trials,
        script=digest(Path(__file__)),
        credit=digest(Path(mount_game.__file__)),
    )
    check(spec, record, verify=verify)
    identity = digest(spec)
    scores = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(programs), cfg["block"]):
            batch = programs[start : start + cfg["block"]]
            tasks = [(p, case, "survey", False) for p, case in itertools.product(batch, trials)]
            label = f"survey-{start:04d}.json"
            if verify and not (folder / label).is_file():
                raise FileNotFoundError(label)
            result = tournament.execute(folder, label, identity, tasks, pool, env)
            if verify:
                from .mount_report import verify_trial

                for (p, case, _, _), measurement in zip(tasks, result, strict=True):
                    verify_trial(measurement, p, case, cfg, plan["duty"])
            n = len(trials)
            for j, p in enumerate(batch):
                scores.append(dict(program=p, **summarize(result[j * n : (j + 1) * n])))
            if not verify:
                best = max(scores, key=lambda r: r["credit"])
                print(
                    "Survey",
                    len(scores),
                    "/",
                    len(programs),
                    best["program"],
                    best["passes"],
                    round(best["credit"], 4),
                    flush=True,
                )
    report = dict(recipe=identity, scores=scores)
    check(folder / "ranking.json", report, verify=verify)
    return report
