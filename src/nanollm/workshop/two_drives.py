"""A paired search for one transmission that passes both drive tests."""

from __future__ import annotations

import json
import math
import platform
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import evaluation, game, league, repair

from . import cache, constant_motor, motor_game, motor_panels, permanent
from . import tooth_rows as rows

CONFIG = game.ROOT / "configs/two-drives.json"
VERIFIER = game.ROOT / "configs/two-drive-verifier.json"
PIN = "b6f88c38d6000ee8326b33255d1870889729720b69895f976eb5210ef261fda6"
SEAL = Path("reports/two-drives-selection.json")
ROOT = Path("runs/two-drives")
ARMS = ("new", "catalog", "mount")
ROUNDS = tuple(f"round{i}" for i in range(4))
SEARCH = ("parents", "screen", "confirm", *ROUNDS)
STAGES = (*SEARCH, "validation")
PANELS = ("test", "refine", "endurance")
SOURCES = ("repair-league", "motor-online", "designer-known", "motor-known")
BLOCK = 12


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different two-drive study")
    cfg = json.loads(CONFIG.read_bytes())
    if (
        cfg["rivals"] != game.PIN
        or cfg["motor"] != motor_game.PIN
        or tuple(cfg["sources"]) != SOURCES
        or tuple(cfg["search"]["arms"]) != ARMS
        or tuple(cfg["geometry"]["rows"]) != rows.carve.TYPES
        or tuple(cfg["search"]["stages"]) != SEARCH
        or cfg["analysis"]["panels"] != motor_game.settings()["analysis"]["panels"]
    ):
        raise ValueError("Unexpected baseline, geometry or evaluation settings")
    return cfg


@lru_cache(maxsize=1)
def identity():
    code = {
        **constant_motor.sources(),
        "workshop/tooth_rows.py": digest(Path(rows.__file__)),
        "workshop/two_drives.py": digest(Path(__file__)),
        "workshop/motor_panels.py": digest(Path(motor_panels.__file__)),
    }
    return dict(
        league=league.identity(),
        torque=constant_motor.host()["binary"],
        code=code,
        numpy=np.__version__,
        host=platform.machine(),
    )


def compatible(host):
    league.consistent(host["league"])
    current = identity()["code"]
    if host["code"] == current:
        return
    # Read-only replay across the cold-start grid correction. Each stage
    # still requires one exact host record, including both file digests.
    pair = json.loads(VERIFIER.read_bytes())
    keys = ("workshop/tooth_rows.py", "workshop/two_drives.py")
    if (
        set(pair["previous"]) != set(keys)
        or pair["current"] != {k: current[k] for k in keys}
        or host["code"] != {**current, **pair["previous"]}
    ):
        raise ValueError("Unexpected simulator or search code")


@dataclass(frozen=True, slots=True)
class Entry:
    design: rows.Design
    source: str
    lane: int

    def record(self):
        return dict(design=self.design.vector, source=self.source, lane=self.lane)

    def ancestor(self):
        return entrants(self.source)[self.lane]

    def replace(self, design):
        return Entry(design, self.source, self.lane)


@lru_cache(maxsize=5)
def entrants(source):
    if source == "opening":
        candidates = game.openings()
    else:
        if source not in SOURCES:
            raise ValueError("Unknown shortlist")
        path = game.ROOT / "reports" / f"{source}.json"
        if digest(path) != settings()["sources"][source]:
            raise ValueError("Changed final designs")
        doc = json.loads(path.read_bytes())
        if doc["launches"] != 5760 or len(doc["final"]) != 12:
            raise ValueError("Incomplete prior self-play run")
        candidates = [game.Build(*v) for v in doc["final"]]
    return tuple(Entry(rows.Design.from_build(b), source, i) for i, b in enumerate(candidates))


def references():
    return dict(
        model=entrants(SOURCES[0]) + entrants(SOURCES[1]),
        known=entrants(SOURCES[2]) + entrants(SOURCES[3]),
        opening=entrants("opening"),
    )


def earlier():
    # Include every training offer, even if the tester never selected it.
    old = {s for cases in motor_panels.independent().values() for s in cases}
    for k in ("validation", "test"):
        old.update(game.panel(k))
        old.update(motor_panels.control_panels.conditions(k))
    for k in (*permanent.SEARCH, "test"):
        old.update(permanent.draws(k, []))
    for i in range(game.settings()["challenge"]["installations"]):
        old.update(evaluation.offers(i))
    for i in range(repair.size()):
        old.update(repair.assignment(i)[1:])
    cfg = motor_game.settings()["search"]
    for step in range(cfg["rounds"]):
        for i in range(cfg["lanes"]):
            old.update(game.draw(cfg["seed"], 0, step, i, count=cfg["offers"]))
    prior = game.settings()["training"]
    for seed in prior["seeds"]:
        for step in range(prior["rounds"]):
            for options in game.offered(seed, step):
                old.update(options)
    return old


@lru_cache(maxsize=1)
def installations():
    cfg = settings()
    search, select, analysis = (cfg[k] for k in ("search", "selection", "analysis"))
    stages = {
        k: tuple(game.draw(search["seed"], i, count=n))
        for i, (k, n) in enumerate(search["stages"].items())
    }
    stages["validation"] = tuple(game.draw(select["seed"], count=select["count"]))
    stages["test"] = tuple(game.draw(analysis["seed"], count=analysis["panels"]["test"][0]))
    primary = [s for panel in stages.values() for s in panel]
    if len(set(primary)) != len(primary) or earlier().intersection(primary):
        raise ValueError("Reused installation")
    for k in PANELS[1:]:
        stages[k] = stages["test"][: analysis["panels"][k][0]]
    return stages


def mode(stage):
    if stage in PANELS:
        _, pitches, dt = settings()["analysis"]["panels"][stage]
        return dict(pitches=pitches, dt=dt)
    if stage not in STAGES:
        raise ValueError("Unknown two-drive stage")
    cfg = settings()["selection" if stage == "validation" else "search"]
    return {k: cfg[k] for k in ("pitches", "dt")}


def perturb(rng, design, scale, change_clock):
    geom = game.settings()

    def move(key):
        value = getattr(design, key)
        low, high = geom["design"][key]
        radius = geom["tolerance"][key + "_angstrom"] * scale
        shifted = value + float(rng.uniform(-radius, radius))
        if shifted < low:
            shifted = 2 * low - shifted
        elif shifted > high:
            shifted = 2 * high - shifted
        return round(shifted, 6)

    span, axial = move("span"), move("axial")
    clock = int(rng.integers(0, 16)) if change_clock else design.clock
    return rows.Design(*design.masks, span, axial, clock)


def screen(parents):
    """Match lineage and mounting exactly before varying one rotor or neither."""
    if len(parents) != 4:
        raise ValueError("Expected two parents from each training motor")
    cfg = settings()
    n = cfg["geometry"]["additional"]
    key = cfg["search"]["mutations"]
    shifts = np.random.default_rng([key, 0])
    out = {arm: [] for arm in ARMS}
    for side, name in enumerate(rows.joint.KEYS):
        menu = rows.inventory(name)
        if len(menu.new) != n or len(menu.legacy) != cfg["geometry"]["original"]:
            raise ValueError("Changed carbon row menu")
        choices = np.random.default_rng([key, 1, side])
        extra = choices.permutation(menu.new).tolist()
        legacy = []
        while len(legacy) < n:
            legacy.extend(choices.permutation(sorted(menu.legacy.values())).tolist())
        for i in range(n):
            slot = side * n + i
            # Rotate the first parent in each block of four. Otherwise one
            # parent would receive every register change and all large shifts.
            entry = parents[(slot + slot // 4) % 4]
            same = perturb(shifts, entry.design, 1 if slot % 2 == 0 else 3, slot % 4 == 3)
            out["mount"].append(entry.replace(same))
            for arm, mask in (("catalog", legacy[i]), ("new", extra[i])):
                cuts = list(same.masks)
                cuts[side] = mask
                out[arm].append(
                    entry.replace(rows.Design(*cuts, same.span, same.axial, same.clock))
                )
    return out


def adjust(survivors, index):
    cfg = settings()["search"]
    out = {}
    for arm in ARMS:
        if len(survivors[arm]) != 8:
            raise ValueError("Wrong survivor count")
        rng = np.random.default_rng([cfg["mutations"], 2, index])
        out[arm] = []
        for e in survivors[arm]:
            out[arm].append(e)
            out[arm].extend(
                e.replace(perturb(rng, e.design, cfg["scale"][index], i == 4)) for i in range(5)
            )
    return out


def unique(groups):
    return list(dict.fromkeys(e.design for batch in groups.values() for e in batch))


def promote(stage, groups, scores):
    """Use only this stage's measurements, with stable ties favoring the incumbent."""

    def top(batch, n):
        if len(batch) < n:
            raise ValueError("Incomplete survivor pool")
        return sorted(batch, key=lambda e: scores[e.design], reverse=True)[:n]

    if stage == "parents":
        return screen([e for source in SOURCES[:2] for e in top(groups[source], 2)])
    if stage == "screen":
        return {a: top(groups[a], 24) for a in ARMS}
    if stage == "confirm":
        return adjust({a: top(groups[a], 8) for a in ARMS}, 0)
    if stage in ROUNDS:
        if any(len(arm) != 48 for arm in groups.values()):
            raise ValueError("Expected eight lineages of six contestants")
        best = {arm: [top(groups[arm][i : i + 6], 1)[0] for i in range(0, 48, 6)] for arm in ARMS}
        if stage == ROUNDS[-1]:
            return {**best, **references()}
        return adjust(best, ROUNDS.index(stage) + 1)
    if stage != "validation" or list(groups) != settings()["selection"]["groups"]:
        raise ValueError("Unexpected selection")
    selected = {k: top(v, 1)[0] for k, v in groups.items()}
    new = selected["new"]
    orig = new.ancestor()
    if (
        orig.source not in SOURCES[:2]
        or sum(a != b for a, b in zip(orig.design.masks, new.design.masks, strict=True)) != 1
    ):
        raise ValueError("Expected a single new tooth edit of a GPT-OSS finalist")
    selected.update(
        ancestor=orig,
        recut=new.replace(new.design.with_mount(orig.design)),
        remount=orig.replace(orig.design.with_mount(new.design)),
    )
    return selected


def inspect(mesh, request, result, trace):
    """Check every torque impulse and recompute extremal contacts before discarding time series."""
    sample = constant_motor.sample(result, trace)
    constant_motor.check_samples(sample, mesh, request, contacts=True)


def plan(stage, groups, previous):
    return dict(
        protocol=PIN,
        stage=stage,
        mode=mode(stage),
        previous=previous,
        installations=[s.vector for s in installations()[stage]],
        groups={k: [entry.record() for entry in group] for k, group in groups.items()},
        order=[b.vector for b in unique(groups)],
    )


def measure(pool, builds, stress, spec):
    """Submit the entire block so that early stops do not leave workers idle."""
    pending = [
        {
            drive: [
                pool.submit(rows.launch, b, c, spec, drive, inspect=inspect)
                for c in stress.trials()
            ]
            for drive in rows.DRIVES
        }
        for b in builds
    ]
    return [{d: [job.result() for job in jobs] for d, jobs in batch.items()} for batch in pending]


def run_stage(root, stage, groups, previous, *, pool=None, reserve=10, emit=None):
    """Reconstruct each test assignment. Store at most 12 designs per receipt."""
    schedule = plan(stage, groups, previous)
    spec = schedule["mode"]
    key = fingerprint(schedule)
    candidates = unique(groups)
    calls = installations()[stage]
    n = len(candidates)
    if n < 1 or not all(groups.values()) or not 1 <= reserve <= 100000:
        raise ValueError("Invalid panel size or reserve")
    points = {b: [] for b in candidates}
    digests = []
    steps = 0
    folder = root / stage
    host = identity() if pool is not None else None
    with league.lock(folder, verify=pool is None):
        for i, stress in enumerate(calls):
            for start in range(0, n, BLOCK):
                path = folder / f"batch-{i:03}-{start:04}.json.gz"
                batch = candidates[start : start + BLOCK]
                request = dict(plan=key, installation=i, first=start)
                new = not path.exists()
                if new:
                    if pool is None:
                        raise ValueError(f"Missing two-drive batch {path.name} in {stage}")
                    cache.budget(folder, reserve, 8_000_000)
                    record = dict(
                        request=request, host=host, data=measure(pool, batch, stress, spec)
                    )
                else:
                    record = league.restore(path)
                    if host is None:
                        host = record["host"]
                        compatible(host)
                    if record["host"] != host or record["request"] != request:
                        raise ValueError("Inconsistent input or host in two-drive batch")
                if set(record) != {"host", "request", "data"}:
                    raise ValueError("Unexpected measurement fields")
                for j, (build, pair) in enumerate(
                    zip(batch, record["data"], strict=True), start=start
                ):
                    points[build].append(rows.verify(build, stress, spec, pair))
                    steps += sum(row["steps"] for cases in pair.values() for row in cases)
                    if emit is not None:
                        emit(stage, i, j, build, stress, pair)
                if new:
                    league.store(path, record)
                    print(
                        stage,
                        "installation",
                        i + 1,
                        "of",
                        len(calls),
                        "design",
                        start + len(batch),
                        "of",
                        n,
                        "steps",
                        steps,
                        flush=True,
                    )
                digests.append(digest(path))
        if len(list(folder.glob("batch-*.json.gz"))) != len(digests):
            raise ValueError("Unexpected two-drive receipts")
    scores = {
        b: tuple(math.fsum(p) / len(calls) for p in zip(*values, strict=True))
        for b, values in points.items()
    }
    stamp = dict(
        plan=key,
        host=host,
        receipts=fingerprint(digests),
        batches=len(digests),
        installations=len(calls),
        slots={k: len(g) for k, g in groups.items()},
        machines=n,
        launches=8 * len(calls) * n,
        steps=steps,
    )
    return stamp, scores


def rank_table(groups, scores):
    return {
        k: [
            dict(**e.record(), score=scores[e.design][0], work_tiebreak=scores[e.design][1])
            for e in group
        ]
        for k, group in groups.items()
    }


def search(root, *, through="validation", pool=None, reserve=10, emit=None):
    if through not in STAGES:
        raise ValueError("Unknown final search stage")
    groups = {k: entrants(k) for k in SOURCES[:2]}
    log = {}
    totals = Counter()
    for stage in STAGES:
        if emit is not None:
            emit.schedule(stage, groups)
        # Each stage is linked to validated receipts from all previous stages.
        stamp, scores = run_stage(
            root, stage, groups, fingerprint(log), pool=pool, reserve=reserve, emit=emit
        )
        if stage not in ("parents", "validation"):
            totals.update(
                {arm: stamp["installations"] * slots for arm, slots in stamp["slots"].items()}
            )
        if stage in ("parents", "validation"):
            stamp["rankings"] = rank_table(groups, scores)
        log[stage] = stamp
        if pool is not None:
            print(
                "Finished",
                stage,
                stamp["launches"],
                "launches",
                stamp["steps"],
                "steps",
                flush=True,
            )
        groups = promote(stage, groups, scores)
        if stage == through and stage != "validation":
            return None
    if totals != Counter(dict.fromkeys(ARMS, settings()["search"]["slots_per_arm"])):
        raise ValueError("Different design budgets")
    return dict(
        version=settings()["version"],
        protocol=PIN,
        inputs=settings()["sources"],
        inventories={k: rows.inventory(k).summary() for k in rows.joint.KEYS},
        slots_per_arm=dict(totals),
        stages=log,
        winners={k: e.record() for k, e in groups.items()},
    )


def locked(sha):
    if not sha or not SEAL.is_file() or digest(SEAL) != sha:
        raise ValueError("Supply the published two-drive selection digest")
    doc = json.loads(SEAL.read_bytes())
    cfg = settings()
    if (
        doc["protocol"] != PIN
        or doc["inputs"] != cfg["sources"]
        or set(doc["stages"]) != set(STAGES)
    ):
        raise ValueError("Unexpected study lock")
    groups = {}
    table = doc["stages"]["validation"]["rankings"]
    for k in cfg["selection"]["groups"]:
        best = max(table[k], key=lambda row: (row["score"], row["work_tiebreak"]))
        entry = Entry(rows.Design(*best["design"]), best["source"], best["lane"])
        if entry.lane < 0 or entry.record() != doc["winners"][k]:
            raise ValueError("Changed validation winner")
        groups[k] = [entry]
    # Reconstruct the parent, tooth transplant and original-tooth counterfactual.
    agreed = promote("validation", groups, {e[0].design: (0, 0) for e in groups.values()})
    if {k: e.record() for k, e in agreed.items()} != doc["winners"]:
        raise ValueError("Changed tooth or mounting intervention")
    return {k: [e] for k, e in agreed.items()}


def evaluate(root, stage, sha, *, pool=None, reserve=10, emit=None):
    if stage not in PANELS:
        raise ValueError("Unexpected two-drive test")
    groups = locked(sha)
    if emit is not None:
        emit.schedule(stage, groups)
    stamp, _ = run_stage(root, stage, groups, sha, pool=pool, reserve=reserve, emit=emit)
    return stamp
