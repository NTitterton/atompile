"""A population search for reliable launches of an indexed 8:16 gear pair."""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile import motion_search as rules
from atompile.fetch import digest

from . import indexed_refinement as paired
from . import pattern_teacher as previous

x, sim = paired.candidates, paired.sim
m, src = sim.m, sim.src
encode = m.c.encode
RULES = Path("configs/motion-search.json")
SPEC = "3165e17182a8b73082483b1c1deecd4f5b518fe950c82c0eed22b7f5cf5b63cf"
COARSE = Path("reports/indexed-motion-pilot.json")
SHORT = Path("reports/indexed-refinement.json")
STATIONARY = Path("reports/reversible-teeth-plan.json")
OUT = Path("reports/motion-proposals.json")
TAPE = Path("reports/motion-search.json.gz")
LIMIT = 3_000_000
PHASES = ("measure", "repeat")


def load(path, limit=LIMIT):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Invalid search file")
    return json.loads(path.read_bytes())


def inputs():
    cfg = load(RULES)
    if (
        digest(RULES) != SPEC
        or cfg["version"] != "motion-search-1"
        or any(
            digest(p) != cfg[k]
            for p, k in [
                (src.REPORT, "fields"),
                (COARSE, "pilot"),
                (SHORT, "refinement"),
                (STATIONARY, "prior"),
            ]
        )
    ):
        raise ValueError("Changed screening inputs")
    a, b = load(COARSE), load(SHORT)
    specs = src.spec()
    modes = rules.SETTINGS
    original = load(STATIONARY)["roles"]
    grids = cfg["grids"]
    if (
        a["fields"] != cfg["fields"]
        or b["fields"] != cfg["fields"]
        or b["pilot"] != cfg["pilot"]
        or a["patterns"] != specs["control"]
        or b["patterns"] != a["patterns"]
        or b["kernel"] != sim.KERNEL
        or b["interval_ps"] != paired.INTERVAL
        or cfg["seed"] != rules.SEED
        or cfg["initial"] != rules.INITIAL
        or cfg["width"] != rules.BATCH
        or cfg["generations"] != rules.ROUNDS
        or tuple(cfg["budgets"]) != rules.BUDGET
        or tuple(cfg["short_budget"]) != rules.PERIOD_KEEP
        or cfg["reserve"] != dict(late=list(rules.LATE), support_nN=rules.SUPPORT, gap=rules.GAP)
        or tuple(cfg["stages"]) != modes
        or cfg["stationary"] != rules.STATIC
        or dict(equal=original["equal"], mixed=original["balanced"]) != rules.STATIC
        or original["reference"] != "0" * 16
        or tuple(cfg["intervals_fs"]) != (40, 20, 5, 1.25)
        or grids[-1] != [1, 1]
        or any(
            grids[j] + [cfg["intervals_fs"][j]] != a["settings"][k]
            for j, k in enumerate(modes[:-1])
        )
    ):
        raise ValueError("Changed search plan")
    for p, doc in [(COARSE, a), (SHORT, b)]:
        if digest(p.with_name(p.name + ".gz")) != doc["tape"]:
            raise ValueError("Different pilot trajectories")
    return cfg, specs["control"]


def header():
    cfg, controls = inputs()
    return dict(
        version="motion-selection-1",
        protocol=SPEC,
        fields=cfg["fields"],
        controls=controls,
        algorithms=sim.signature(),
        budget=cfg["budgets"],
        seed=cfg["seed"],
        sources={
            module.__name__: digest(Path(module.__file__))
            for module in (paired, x, rules, rules.pilot, sim.p, sim.p.m, previous, previous.game)
        },
        engine=digest(Path(__file__)),
    )


def raw(path, limit=4_000_000):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Invalid compressed predictions")
    with gzip.open(path, "rb") as f:
        buf = f.read(limit + 1)
    if len(buf) > limit or encode(records := json.loads(buf)) != buf:
        raise ValueError("Noncanonical predictions")
    return records


def controls(names):
    grids = raw(COARSE.with_name(COARSE.name + ".gz"))
    grids["matched"] = raw(SHORT.with_name(SHORT.name + ".gz"))
    return {
        w: [rules.tally(np.array(grids[k][i], dtype="<f8")) for k in rules.SETTINGS]
        for i, w in enumerate(names)
    }


def batch(k, words, fields, workers, prior, reverse):
    """Only the native summation and integration share threads."""
    cfg, known = inputs()
    fixed = set(known) | set(rules.STATIC.values())
    params = {w: x.params(w, rebuild=(k >= 2 or w in fixed)) for w in words}
    step = cfg["intervals_fs"][k]
    if [fields.step, fields.lag] != cfg["grids"][k]:
        raise ValueError("Wrong field resolution")
    increment = -1 if reverse else 1
    indices = list(range(rules.N))[::increment]

    def evaluate(w):
        grid = fields.prepare(w)
        if k == 3:
            values = paired.trace(grid, params[w], reverse)
        else:
            values = sim.drive(grid, params[w], step, indices)[::increment]
        rec = rules.tally(values)
        if w in prior and prior[w][k] != rec:
            raise ValueError("Search altered a calibrated launch")
        return [w, rec.pack()]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(evaluate, words[::increment]))[::increment]


def path(home, phase, i):
    root = home / phase
    if (
        phase not in PHASES
        or home.is_symlink()
        or root.is_symlink()
        or not 0 <= i < rules.ROUNDS + 4
    ):
        raise ValueError("Unexpected screening stage")
    return root / f"{i:03d}.json"


def generate(home, root, phase, workers, reserve):
    if (
        home.is_symlink()
        or root.is_symlink()
        or phase not in PHASES
        or type(workers) is not int
        or not 1 <= workers <= 6
        or home.resolve() == root.resolve()
        or home.resolve() in root.resolve().parents
        or root.resolve() in home.resolve().parents
    ):
        raise ValueError("Expected separate search and field folders")
    cfg, known = inputs()
    first, second = PHASES
    reverse = phase == second
    prefix = path(home, phase, 0).parent
    prefix.mkdir(parents=True, exist_ok=True, mode=0o700)
    m.f.budget(home, reserve, 4 * LIMIT)
    src.write_once(home / "inputs.json", encode(header()), reverse)
    if reverse and not path(home, first, rules.ROUNDS + 3).is_file():
        raise ValueError("Complete the first traversal before verification")
    blocked = previous.excluded()
    prior = controls(known)
    blocks = src.load(cfg["fields"], root)
    sim.native()
    x.reference()
    population = {}
    for i in range(rules.ROUNDS + 4):
        k = max(0, i - rules.ROUNDS)
        if not k:
            words = (
                rules.initial(known, blocked) if not i else rules.children(population, i, blocked)
            )
        else:
            words = rules.reduce_pool(population, k, known)
        if i == 0 or k:
            fields = x.reduce_fields(blocks, *cfg["grids"][k])
        dest = path(home, phase, i)
        data = load(dest) if dest.exists() else batch(k, words, fields, workers, prior, reverse)
        if [w for w, _ in data] != words:
            raise ValueError("Unexpected set of gear proposals")
        if reverse:
            src.write_once(path(home, first, i), encode(data), True)
        src.write_once(dest, encode(data), False)
        arm = {w: [*population.get(w, ()), rules.Outcome.unpack(r)] for w, r in data}
        if k:
            population = arm
        else:
            population.update(arm)
        print(phase, i, rules.SETTINGS[k], len(population), len(arm), flush=True)
    if not reverse:
        return
    src.write_once(home / "checked.json", encode(header()), False)


def collect(home):
    if (
        home.is_symlink()
        or not home.is_dir()
        or {p.name for p in home.iterdir()} != {"inputs.json", "checked.json", *PHASES}
    ):
        raise ValueError("Missing or unexpected search phases")
    doc = encode(header())
    for file in ("inputs.json", "checked.json"):
        src.write_once(home / file, doc, True)
    schedule = list(range(rules.ROUNDS + 4))
    for phase in PHASES:
        if set((home / phase).iterdir()) != {path(home, phase, i) for i in schedule}:
            raise ValueError("Incomplete population")
    records = []
    for i in schedule:
        row = load(path(home, PHASES[0], i))
        for phase in PHASES:
            src.write_once(path(home, phase, i), encode(row), True)
        records.append(row)
    return records


def assess(ledger):
    cfg, known = inputs()
    population, roles, history = rules.replay(ledger, known, previous.excluded())
    if list(roles) != cfg["nominations"] + list(rules.STATIC) or any(
        population[w] != seq for w, seq in controls(known).items()
    ):
        raise ValueError("Changed controls or selected roles")
    drawings = {}
    for w in roles.values():
        x.params(w, rebuild=True)
        drawings[w] = sim.p.assembly(w)[1]
    if len({item["follower"] for item in drawings.values()}) != 6:
        raise ValueError("Duplicate selected design")
    final = {
        w: dict(
            scores=rules.summaries(out),
            masks={k: v.pack() for k, v in zip(rules.SETTINGS, out, strict=True)},
        )
        for w, out in population.items()
    }
    return dict(
        **header(),
        rounds=history,
        roles=roles,
        drawings=drawings,
        final=final,
        estimates=sum(rules.BUDGET) * rules.N,
    )


def pack(home, phase, reserve):
    if phase not in ("record", "verify", "check"):
        raise ValueError("Invalid selection phase")
    recording = phase == "record"
    if recording:
        if any(p.is_symlink() or p.exists() for p in (OUT, TAPE)):
            raise ValueError("Use fresh records")
        m.f.budget(OUT.parent, reserve, 2 * LIMIT)
    history = raw(TAPE, LIMIT) if phase == "check" else collect(home)
    report = assess(history)
    body = encode(history)
    if len(body) > LIMIT:
        raise ValueError("Oversized selection trace")
    if recording:
        src.write_once(TAPE, gzip.compress(body, mtime=0), False)
    if history != raw(TAPE, LIMIT):
        raise ValueError("Different trajectories")
    src.write_once(OUT, encode(dict(**report, trace=digest(TAPE))), not recording)
    print("checked", report["estimates"], digest(OUT), flush=True)
    return report


def selections(pin):
    if digest(OUT) != pin:
        raise ValueError("Changed commitment")
    return pack(None, "check", 0)
