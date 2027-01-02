"""Measure a single five-edit gear. Rebuild both controls from the Third Grid records."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import five_edits as g
from atompile.fetch import digest

from . import third_grid as earlier

grid, d = g.grid, g.d
m, cfg = earlier.m, earlier.cfg
launch, check_equal, encode = earlier.launch, earlier.check_equal, d.encode
PHASES = m.PHASES
OUT, RAW = g.OUT, g.RAW
LIMIT = 24_000_000


def fixture(drawings, registered):
    if set(drawings) != set(g.WORDS) or g.FIVE in registered:
        raise ValueError("Different direct comparison")
    for name in g.CONTROLS.values():
        check_equal(drawings[name], registered[name])
    if any(v["name"] != k or v["mass_mDa"] != g.loads.MASS for k, v in drawings.items()):
        raise ValueError("Different wheel mass or identity")
    for key in (
        "driver",
        "driver_atoms",
        "follower_atoms",
        "interior",
        "diameters_A",
        "envelope_A",
    ):
        if len({encode(v[key]) for v in drawings.values()}) != 1:
            raise ValueError("Different frame")
    new, old = (drawings[name]["program"] for name in (g.FIVE, g.SIX))
    if (
        len(new) != 16
        or [i for i in range(16) if new[i] != old[i]] != [4]
        or new[4] != drawings[g.REF]["program"][4]
        or len({v["follower"] for v in drawings.values()}) != 3
    ):
        raise ValueError("Only site 4 can return to Uniform")


def prepare(simulate):
    pins = g.settings()["sources"]
    parent = d.read(grid.PLAN, pins[str(grid.PLAN)])
    scores = g.selection(pins)
    spec = cfg.settings()
    _, stamp = m.identity(simulate)
    check_equal(stamp["kernels"], parent["kernels"])
    drawings = {w: m.p.assembly(w)[1] for w in g.WORDS}
    fixture(drawings, parent["drawings"])
    jobs = g.jobs()
    plan = dict(
        version=g.VERSION,
        protocol=g.PIN,
        solver=digest(Path(__file__)),
        scoring=digest(Path(g.__file__)),
        sources=pins,
        kernels=stamp["kernels"],
        service=d.stamp(spec),
        scores=scores,
        drawings=drawings,
        order=d.stamp(jobs),
        launches=len(jobs),
        controls=len(jobs) * len(g.CONTROLS),
        repeats=2,
    )
    return plan, spec, drawings, jobs


def file_plan(verify):
    plan = prepare(False)[0]
    if g.PLAN.is_symlink() or g.PLAN.exists() != verify:
        raise ValueError("Use an empty plan destination or review the original")
    earlier.base.search.src.write_once(g.PLAN, encode(plan), verify)
    check_equal(json.loads(g.PLAN.read_bytes()), plan)
    print(g.PLAN, digest(g.PLAN), plan["order"], plan["launches"], flush=True)


def restore(pin, simulate):
    doc = d.read(g.PLAN, pin)
    plan, spec, drawings, jobs = prepare(simulate)
    check_equal(doc, plan)
    return dict(protocol=g.PIN, plan=pin), spec, drawings, jobs


def controls(pin):
    """Regrade the full earlier study before reading any result as a control."""
    doc = d.read(grid.OUT, pin)
    if doc["plan"] != g.settings()["sources"][str(grid.PLAN)]:
        raise ValueError("Different control plan")
    source = earlier.restore(doc["plan"], False)
    info, spec, drawings, jobs, bands, prior = source
    data = d.read(grid.RAW, doc["archive"], earlier.LIMIT, packed=True)
    expected = earlier.evaluate(*source, data)
    check_equal(doc, dict(**expected, archive=doc["archive"]))
    selected = {w: bands[w] for w in g.CONTROLS.values()}
    raw = dict(prior)
    raw.update({tuple(row["key"]): row["result"] for row in data})
    extras = {
        key: launch(key, spec, drawings, row)[1] for key, row in raw.items() if key[0] in selected
    }
    full = grid.extended(selected, extras)
    for w, panel in full.items():
        check_equal(grid.coverage(grid.passed(panel))[0], doc["counts"][w])
    check_equal(spec, cfg.settings())
    return full


def control():
    _, spec, drawings, _ = prepare(True)
    fixed = earlier.two.verify_controls()
    for i, dt in [(0, "5fs"), (7, "1.25fs")]:
        key = (g.REF, i, 2, dt)
        raw, score = launch(key, spec, drawings)
        check_equal(score, fixed[2][dt][g.loads.CODE[i]])
        print("verified", key, raw["steps"], flush=True)


def path(root, phase, key):
    grid.address(*key)
    if phase not in PHASES or key[0] != g.FIVE or root.is_symlink() or (root / phase).is_symlink():
        raise ValueError("Invalid integration request")
    f = root / phase / (".".join(map(str, key)) + ".json.gz")
    if f.is_symlink():
        raise ValueError("Unsafe destination")
    return f


def inventory(root, phase, keys):
    expected = {path(root, phase, k) for k in keys}
    folder = root / phase
    if not folder.is_dir() or set(folder.iterdir()) != expected or len(expected) != len(keys):
        raise ValueError("Different trial inventory")


def load(root, phase, key, info):
    payload = m.common.read(path(root, phase, key), cfg.LIMIT)
    if encode(payload) != encode(
        dict(study=info, phase=phase, key=list(key), result=payload["result"])
    ):
        raise ValueError("Different trial identity")
    return payload["result"]


def visit(root, phase, key, info, spec, drawings, reserve):
    target = path(root, phase, key)
    old = load(root, PHASES[0], key, info) if phase == PHASES[1] else None
    if not target.exists():
        cfg.budget(root, reserve, 4_000_000)
        row, _ = launch(key, spec, drawings)
        m.common.save(target, dict(study=info, phase=phase, key=list(key), result=row), cfg.LIMIT)
    current = load(root, phase, key, info)
    if old is not None and encode(old) != encode(current):
        raise ValueError("Repeat changed a direct result")
    launch(key, spec, drawings, current)
    return current["steps"]


def run(phase, root, pin, workers, reserve):
    if (
        phase not in PHASES
        or type(workers) is not int
        or not 1 <= workers <= 12
        or root.is_symlink()
        or (root / phase).is_symlink()
        or phase == PHASES[0]
        and (root / PHASES[1]).exists()
    ):
        raise ValueError("Use the two traversals in order")
    info, spec, drawings, jobs = restore(pin, True)
    if phase == PHASES[1]:
        inventory(root, PHASES[0], jobs)
        jobs.reverse()
    (root / phase).mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg.budget(root, reserve, 48_000_000)

    def one(k):
        return visit(root, phase, k, info, spec, drawings, reserve)

    n = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, steps in enumerate(pool.map(one, jobs), 1):
            n += steps
            if not i % 48 or i == len(jobs):
                print(phase, i, "of", len(jobs), "launches", n, "steps", flush=True)
    inventory(root, phase, jobs)


def collect(root, info, jobs):
    if root.is_symlink() or {v.name for v in root.iterdir()} != set(PHASES):
        raise ValueError("Need both traversals")
    for p in PHASES:
        inventory(root, p, jobs)
    records = []
    for key in jobs:
        a, b = [load(root, p, key, info) for p in PHASES]
        if encode(a) != encode(b):
            raise ValueError("Different launch records")
        records.append(dict(key=list(key), result=a))
    return records


def evaluate(info, spec, drawings, jobs, third, rows):
    if jobs != g.jobs():
        raise ValueError("Different five-edit schedule")
    known = controls(third)
    plan = d.read(g.PLAN, info["plan"])
    trials = {}
    counts = Counter()
    steps = 0
    for key, row in zip(jobs, rows, strict=True):
        raw = row["result"]
        check_equal(row, dict(key=list(key), result=raw))
        _, trials[key] = launch(key, spec, drawings, raw)
        counts[raw["status"]] += 1
        steps += raw["steps"]
    verdict = g.grade(plan["scores"], known, trials)
    return dict(
        **info,
        **verdict,
        third=third,
        reused=plan["controls"],
        recorded=len(rows),
        repeated=len(rows),
        steps=steps,
        states=dict(counts),
        payload=d.stamp(rows),
    )


def archive(phase, root, pin, third, reserve):
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or p.exists() == fresh for p in (OUT, RAW)
    ):
        raise ValueError("Expected new destinations or both reports")
    info, spec, drawings, jobs = restore(pin, False)
    rows = m.common.read(RAW, LIMIT) if phase == "check" else collect(root, info, jobs)
    result = evaluate(info, spec, drawings, jobs, third, rows)
    if fresh:
        cfg.budget(RAW.parent, reserve, 2 * LIMIT)
        m.common.save(RAW, rows, LIMIT)
    check_equal(m.common.read(RAW, LIMIT), rows)
    outcome = dict(**result, archive=digest(RAW))
    earlier.base.search.src.write_once(OUT, encode(outcome), not fresh)
    check_equal(json.loads(OUT.read_bytes()), outcome)
    print(
        OUT, digest(OUT), outcome["primary"], outcome["secondary"], outcome["recorded"], flush=True
    )
