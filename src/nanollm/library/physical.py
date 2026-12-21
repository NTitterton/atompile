"""Build the action library from supervision, then measure the three fitting partitions."""

from __future__ import annotations

import itertools
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from atompile.tasks import seed
from nanollm.gears.tournament import fingerprint
from nanollm.synthesis import questions, space, teachers

PLAN = Path("configs/library.json")
PREVIOUS = Path("configs/synthesis.json")
ASSEMBLY = Path("artifacts/atompile/assemblies")
BASE = Path("runs/synthesis")
ROOT = Path("runs/library")
ROLES = ("screen", "supervision", "play", "validation")
read = teachers.load


def nominations(cfg, prior, root=ASSEMBLY):
    """Read the original training motions alone. Rank within period and torque sign."""
    path = root / "assembly_motion-train.parquet"
    manifest = read(root / "manifest.json")
    if digest(path) != manifest["files"][path.name]["sha256"] or manifest["settings"] != prior:
        raise ValueError("Unexpected upstream training archive")
    rows = pq.read_table(path).to_pylist()
    want = prior["supervision"]["windows_per_pair"] * prior["supervision"]["programs"]
    pools = defaultdict(list)
    counts = defaultdict(int)
    for r in rows:
        if (
            r["split"] != "train"
            or r["pair"] not in prior["training_pairs"]
            or r["goal"] != "delivery"
            or r["support_nn"] != 6
            or r["challenge"] != 0
            or r["cold_start"]
            or r["pitch_ps"] not in prior["pitch_times"]["train"]
            or abs(r["load_pn_nm"]) not in prior["loads"]["train"]
        ):
            raise ValueError("Only warm nominal training measurements are eligible")
        counts[r["pair"]] += 1
        if r["admissible"] and (r["driver_edit"] or r["follower_edit"]):
            pools[r["pair"], r["pitch_ps"], int(np.sign(r["load_pn_nm"]))].append(r)
    out = {}
    for pair in prior["training_pairs"]:
        if counts[pair] != want:
            raise ValueError("Incomplete proposal pool")
        groups = []
        for t, s in itertools.product(prior["pitch_times"]["train"], (-1, 1)):
            order = sorted(
                pools[pair, t, s], key=lambda r: (-r["utility"], r["window_id"], r["candidate"])
            )
            groups.append(iter(order))
        used = {(0, 0)}
        choices = [None]
        while len(choices) <= cfg["nominees"]:
            added = 0
            for group in groups:
                for r in group:
                    cuts = r["driver_edit"], r["follower_edit"]
                    if cuts in used:
                        continue
                    used.add(cuts)
                    choices.append(
                        dict(
                            edits=list(cuts),
                            span=r["span_angstrom"],
                            axial=r["axial_angstrom"],
                            registration=r["registration"],
                            window_id=r["window_id"],
                            candidate=r["candidate"],
                        )
                    )
                    added += 1
                    break
                if len(choices) > cfg["nominees"]:
                    break
            if not added:
                raise ValueError("Insufficient distinct edit pairs")
        out[pair] = choices
    return out


def project(window, entry):
    if entry is None:
        return list(space.CENTER)

    def nearest(start, menu, target):
        return min(range(len(menu)), key=lambda i: abs(start + menu[i] - target))

    return [
        *entry["edits"],
        nearest(window.span, space.SPACING, entry["span"]),
        nearest(window.axial, space.AXIAL, entry["axial"]),
        entry["registration"],
    ]


def programs(window, archive):
    rows = [project(window, c) for c in archive[window.pair]]
    if rows[0] != list(space.CENTER) or len(set((a, b) for a, b, *_ in rows)) != len(rows):
        raise ValueError("Missing center or duplicate library programs")
    return rows


def reverse(archive):
    return [
        None
        if c is None
        else {
            **c,
            "edits": c["edits"][::-1],
            "axial": -c["axial"],
            "registration": c["registration"] % 8,
        }
        for c in archive
    ]


def select(scores, count):
    """Greedily cover measured requests. Resolve ties by mean utility, then first slot."""
    x = np.asarray(scores, dtype=np.float64)
    if (
        x.ndim != 2
        or not len(x)
        or not 1 < count <= x.shape[1]
        or not np.isfinite(x).all()
        or np.max(np.abs(x)) > 1.00001
    ):
        raise ValueError("Expected finite request by candidate utilities")
    indices = [0]
    best = x[:, 0]
    means = x.mean(0)
    curve = [float(best.mean())]
    while len(indices) < count:
        totals = np.maximum(best[:, None], x).mean(0)
        i = max(
            (i for i in range(len(means)) if i not in indices),
            key=lambda i: (totals[i], means[i], -i),
        )
        indices.append(i)
        best = np.maximum(best, x[:, i])
        curve.append(float(best.mean()))
    return dict(indices=indices, mean_best=curve)


def requests(cfg, prior, role):
    if role in ("play", "validation"):
        return questions.split_requests(prior, role)
    if role not in ("screen", "supervision"):
        raise ValueError("Unknown library partition")
    out = []
    for pair in prior["training_pairs"]:
        values = space.windows(prior, "supervision", pair)
        if role == "screen":
            rng = np.random.default_rng(seed(f"{cfg['seed']}/{pair}/screen"))
            values = [values[j] for j in rng.permutation(len(values))[: cfg[role]["per_pair"]]]
        out.extend(space.Request(w, 6, "delivery") for w in values)
    return out


def variants(req, role, prior):
    if role in ("screen", "supervision"):
        source = prior["supervision"]
        return [
            space.Request(req.window, k, g)
            for k, g in itertools.product(source["support"], source["goals"])
        ]
    return [req]


def stresses(cfg, req, role, i):
    if role in ("screen", "supervision"):
        # Same physical perturbations for all goals and support thresholds in a window.
        config = dict(cfg, seed=f"{cfg['seed']}/{role}", play=cfg[role])
        return space.stresses(config, req, "play", i)
    return space.stresses(cfg, req, role, i)


def measures(block, role, prior):
    req = space.Request.read(block["request"])
    for target in variants(req, role, prior):
        utility = []
        for results in block["physical"]:
            obs = (
                results
                if target == req
                else [space.rerate(t, target.support, target.goal) for t in results]
            )
            utility.append(space.robustness(obs))
        yield target, utility


@dataclass
class Phase:
    root: Path
    role: str
    cfg: dict
    choices: dict
    identity: str

    @classmethod
    def open(cls, root, role, cfg, prior, choices, *, create):
        folder = root / role
        path = folder / "recipe.json"
        recipe = dict(
            role=role,
            cfg=cfg,
            prior=prior,
            choices=choices,
            code=digest(Path(__file__)),
            upstream=digest(ASSEMBLY / "assembly_motion-train.parquet"),
            simulator=teachers.provenance(prior),
        )
        if create:
            teachers.persist(path, recipe)
        if read(path) != recipe:
            raise ValueError(f"Changed physical library recipe {role}")
        return cls(folder, role, cfg, choices, digest(path))

    def job(self, req, index):
        return dict(
            signature=self.identity,
            request=req.record(),
            index=index,
            conditions=stresses(self.cfg, req, self.role, index),
            programs=programs(req.window, self.choices),
        )

    def read(self, req, index):
        data = read(self.root / f"case-{index:04d}.json")
        job = self.job(req, index)
        if (
            data["sha256"] != fingerprint(data["block"])
            or any(data["block"][k] != v for k, v in job.items())
            or len(data["block"]["physical"]) != len(job["programs"])
            or any(len(r) != len(job["conditions"]) for r in data["block"]["physical"])
        ):
            raise ValueError("Altered library trials")
        return data

    def measure(self, domain, pool, req, index):
        file = self.root / f"case-{index:04d}.json"
        if not file.exists():
            job = self.job(req, index)
            config = self.cfg[self.role]
            jobs = [
                (req, p, c, config["pitches"], config["dt"])
                for p in job["programs"]
                for c in job["conditions"]
            ]
            all_trials = list(pool.map(domain.measure, jobs))
            n = len(job["conditions"])
            block = dict(
                **job, physical=[all_trials[j : j + n] for j in range(0, len(all_trials), n)]
            )
            atomic_json(file, dict(sha256=fingerprint(block), block=block))
        return self.read(req, index)


def freeze(root, phase, prior, keys, values, *, create):
    cfg = phase.cfg
    role = phase.role
    data = dict(role=role, source=phase.identity, blocks=keys)
    if role == "screen":
        archive = {}
        stats = {}
        for pair, menu in phase.choices.items():
            scores = [u for r, u in values if r.window.pair == pair]
            stats[pair] = select(scores, cfg["size"])
            archive[pair] = [menu[i] for i in stats[pair]["indices"]]
        archive["S16-S8"] = reverse(archive["S8-S16"])
        data.update(archive=archive, selection=stats)
    elif role == "supervision":
        fixed = {}
        for pair in prior["training_pairs"]:
            scores = np.array([u for r, u in values if r.window.pair == pair])
            fixed[pair] = int(scores.mean(0).argmax())
        fixed["S16-S8"] = fixed["S8-S16"]
        data.update(fixed=fixed)
    data["values"] = fingerprint([[r.record(), u] for r, u in values])
    record = root / role / "frozen.json"
    if create:
        teachers.persist(record, data)
    if read(record) != data:
        raise ValueError("Changed library scores or coverage")
    return data


def evaluate(root, cfg, prior, domain, role, choices, *, workers=0):
    if not 0 <= workers <= 12 or role not in ROLES:
        raise ValueError("Unexpected fitting partition or worker count")
    phase = Phase.open(root, role, cfg, prior, choices, create=bool(workers))
    group = requests(cfg, prior, role)
    keys = []
    values = []
    steps = 0
    with ThreadPoolExecutor(max_workers=workers or 1) as pool:
        for i, req in enumerate(group):
            data = phase.measure(domain, pool, req, i) if workers else phase.read(req, i)
            keys.append(data["sha256"])
            block = data["block"]
            values.extend(measures(block, role, prior))
            steps += sum(t["steps"] for group_results in block["physical"] for t in group_results)
            if (i + 1) % 20 == 0 or i + 1 == len(group) or i == 0:
                print(role, i + 1, "of", len(group), steps, "steps", flush=True)
    if len(set(r for r, _ in values)) != len(values):
        raise ValueError("Repeated library request")
    return freeze(root, phase, prior, keys, values, create=bool(workers)), dict(values)


def operating_tests(cfg, prior):
    """The test grid is disjoint from the full earlier protocol by both speed and load."""
    spec = cfg["test"]
    for field in ("loads", "pitch_times"):
        earlier = set(itertools.chain.from_iterable(prior[field].values()))
        if earlier.intersection(spec[field]):
            raise ValueError("Repeated assembly test conditions")
    result = []
    goals = list(itertools.product(prior["supervision"]["support"], prior["supervision"]["goals"]))
    for pair in prior["training_pairs"] + prior["transfer_pairs"]:
        bases = list(
            itertools.product(
                (round(space.lower(pair) + j * 0.25, 3) for j in range(4, 17)), range(-3, 4)
            )
        )
        rng = np.random.default_rng(seed(f"{cfg['seed']}/{pair}/fresh"))
        order = []
        count = 0
        for load, sign, pitch in itertools.product(spec["loads"], (-1, 1), spec["pitch_times"]):
            for j in rng.permutation(len(bases))[: spec["per_cell"]]:
                if count % len(goals) == 0:
                    order.extend(rng.permutation(len(goals)).tolist())
                allowed, goal = goals[order[count]]
                count += 1
                result.append(
                    space.Request(space.Window(pair, *bases[j], load * sign, pitch), allowed, goal)
                )
    if len(set(r.window for r in result)) != len(result):
        raise ValueError("Repeated library test window")
    return result


def run(root, roles, workers):
    cfg, prior = read(PLAN), read(PREVIOUS)
    domain = space.Domain()
    nominees = nominations(cfg, prior)
    for role in roles:
        choices = nominees if role == "screen" else read(root / "screen/frozen.json")["archive"]
        result, _ = evaluate(root, cfg, prior, domain, role, choices, workers=workers)
        print(role, fingerprint(result), flush=True)
