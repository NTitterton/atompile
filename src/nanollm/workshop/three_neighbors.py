"""Intervene on three adjacent sites and reconstruct the closest pair at every minimum."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import three_neighbors as rules
from atompile.fetch import digest

from . import opposite_teeth as old
from . import reward_steps as earlier

d, m, r = rules.d, old.m, rules.current
TOOLS = Path("scripts/workshop/three_neighbors.py")
LIMIT = 22_000_000


def history(pin):
    doc = d.read(r.QUESTIONS, pin)
    paths = doc["previous"]
    past, blocked = earlier.history.exclusions()
    if d.encode(r.unseen(paths, past, blocked)) != d.encode(doc):
        raise ValueError("Different previous split")
    prior, start = r.prior.locked(paths)
    used = set(past)
    used.update(r.e.cycle(w) for i, word in enumerate(start) for w in r.e.neighborhood(word, i))
    used.update(
        r.e.cycle(w) for route in prior["frames"].values() for panel in route for w in panel
    )
    if d.stamp(sorted(used)) != doc["excluded"]:
        raise ValueError("Wrong history through the last step")
    used.update(r.e.cycle(w) for w in r.words(r.fresh(pin), r.M))
    return used, blocked


def draw(pin, verify, reserve):
    plan = rules.register(pin, *history(pin))
    rules.names(plan)
    m.f.budget(rules.PLAN.parent, reserve, d.LIMIT)
    m.q.write_once(rules.PLAN, d.encode(plan), verify)
    print(rules.PLAN, digest(rules.PLAN), plan["history"], plan["rejected"], flush=True)


def binding(cfg, live):
    _, s, _ = old.prepare(cfg["sources"][str(rules.old.PLAN)], live)
    if (
        s["steps_fs"] != cfg["steps_fs"]
        or s["permissions"] != {k: cfg[k] for k in ("supply_cap_eV", "clearance_floor")}
        or any(old.start(i, 0, h)[0]["load_pn_nm"] != -rules.old.LOADS[i] for i, _, h in rules.JOBS)
    ):
        raise ValueError("Different original launches")
    return dict(
        version=rules.VERSION,
        protocol=rules.PIN,
        kernels=s["kernels"],
        previous=d.stamp(s),
        tool=digest(TOOLS),
        code={
            module.__name__: digest(Path(module.__file__)) for module in (rules, r, earlier, old)
        },
        script=digest(Path(__file__)),
        loads=cfg["loads_pN_nm"],
        steps=cfg["steps_fs"],
        mass_mDa=d.loads.MASS,
    )


def group(word, reverse=False, saved=None):
    if saved is not None and len(saved) != len(rules.JOBS):
        raise ValueError("Need six direct records")
    gear, _ = old.outline(word)
    jobs = list(enumerate(rules.JOBS))
    if reverse:
        jobs.reverse()
    rows = [old.launch(gear, word, key, {}, None if saved is None else saved[j]) for j, key in jobs]
    return rows[::-1] if reverse else rows


def calibration(workers, live):
    if type(workers) is not int or not 1 <= workers <= 10:
        raise ValueError("Invalid calibration worker count")
    cfg = rules.settings()
    binding(cfg, live)
    plan = d.read(rules.old.PLAN, cfg["sources"][str(rules.old.PLAN)])
    data = m.common.read(rules.old.RAW, old.LIMIT)
    words = [w for j in cfg["check_backgrounds"] for w in plan["assignments"][j]]
    if len(set(words)) != 16:
        raise ValueError("Missing control wheel")
    old.variable()

    def one(word):
        rows = {tuple(v["key"]): v for v in data[word]}
        expected = [rows[k] for k in rules.JOBS]
        trial = group(word, True) if live else group(word, saved=expected)
        if d.encode(trial) != d.encode(expected):
            raise ValueError("Earlier endpoint or closest pair changed")
        return len(trial), sum(int(row["ok"]) for row in trial)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        checks = list(pool.map(one, words))
    return dict(
        groups=len(checks),
        launches=sum(n for n, _ in checks),
        passed=sum(n for _, n in checks),
        words=d.stamp(words),
    )


def prepare(pin, live):
    cfg = rules.settings()
    plan = d.read(rules.PLAN, pin)
    names = rules.names(plan)
    if d.encode(rules.register(plan["previous"], *history(plan["previous"]))) != d.encode(plan):
        raise ValueError("Changed history or counterfactual sample")
    return plan, names, dict(binding(cfg, live), plan=pin)


def run(phase, pin, root, workers, reserve):
    if (
        phase not in m.PHASES
        or type(workers) is not int
        or not 1 <= workers <= 10
        or root.is_symlink()
        or (root / phase).is_symlink()
        or (phase == m.PHASES[0] and (root / m.PHASES[1]).exists())
    ):
        raise ValueError("Invalid traversal")
    _, names, study = prepare(pin, True)
    tag = d.stamp(study)
    reverse = phase == m.PHASES[1]
    if reverse:
        old.inventory(root, m.PHASES[0], names)
        names.reverse()
    (root / phase).mkdir(mode=0o700, exist_ok=True, parents=True)
    m.f.budget(root, reserve, 2 * LIMIT)
    old.variable()

    def one(w):
        target = old.path(root, phase, w)
        if not target.exists():
            m.f.budget(root, reserve, old.ONE * workers)
            records = group(w, reverse)
            m.common.save(target, dict(phase=phase, study=tag, name=w, records=records), old.ONE)
        observed = old.load(root, phase, w, tag)
        if reverse and d.encode(observed) != d.encode(old.load(root, m.PHASES[0], w, tag)):
            raise ValueError("Different trajectory on repeat")
        return sum(z["result"]["steps"] for z in observed)

    steps = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, used in enumerate(pool.map(one, names), 1):
            steps += used
            if not i % 8:
                print(phase, i, "of", len(names), "wheels", steps, "steps", flush=True)
    old.inventory(root, phase, names)


def collect(root, names, stamp):
    if root.is_symlink() or {p.name for p in root.iterdir()} != set(m.PHASES):
        raise ValueError("Expected two traversals")
    for mode in m.PHASES:
        old.inventory(root, mode, names)
    values = {}
    for w in names:
        a, b = (old.load(root, k, w, stamp) for k in m.PHASES)
        if d.encode(a) != d.encode(b):
            raise ValueError("The repeated measurements differ")
        values[w] = a
    return values


def evaluate(data, plan, names):
    if set(data) != set(names):
        raise ValueError("Unexpected set of interventions")
    choices = {}
    failures = Counter()
    locations = Counter()
    steps = 0
    margins = []
    for word in names:
        for row in group(word, saved=data[word]):
            i, _, h = row["key"]
            choices[word, i, h] = row["ok"]
            result = row["result"]
            steps += result["steps"]
            failures.update(result["failed"])
            if row["blocked"]:
                failures["supply"] += 1
            z = row["variable_tooth"]
            if row["closest"] is None:
                locations["unseated"] += 1
            else:
                locations["shared" if z is None else str(z)] += 1
                distance = result["min_r_over_sigma"] - 0.68
                margins.append((abs(distance), word, i, h, distance))
    return dict(
        **rules.score(plan, choices),
        recorded=len(choices),
        repeated=len(choices),
        integration_steps=steps,
        payload=d.stamp(data),
        nearest_by_tooth=dict(locations),
        failures=dict(failures),
        nearest_threshold=list(min(margins)) if margins else None,
    )


def archive(phase, pin, root, reserve):
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        f.is_symlink() or f.exists() == fresh for f in (rules.OUT, rules.RAW)
    ):
        raise ValueError("Use new files for record, existing ones to replay")
    plan, names, study = prepare(pin, False)
    values = (
        m.common.read(rules.RAW, LIMIT)
        if phase == "check"
        else collect(root, names, d.stamp(study))
    )
    result = evaluate(values, plan, names)
    if fresh:
        m.f.budget(rules.OUT.parent, reserve, 2 * LIMIT)
        m.common.save(rules.RAW, values, LIMIT)
    if phase != "check" and d.encode(m.common.read(rules.RAW, LIMIT)) != d.encode(values):
        raise ValueError("Different exported launches")
    report = dict(**study, **result, controls=calibration(1, False), archive=digest(rules.RAW))
    m.q.write_once(rules.OUT, d.encode(report), not fresh)
    print(rules.OUT, digest(rules.OUT), report["counts"], len(report["exact"]), flush=True)
