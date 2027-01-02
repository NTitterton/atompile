"""Complete the third time grid for the fixed Two Cuts and Eight Moves nominees."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import third_grid as g
from atompile.fetch import digest

from . import brake_steps as old
from . import eight_finals as rim

two, d, loads = rim.direct, g.d, g.loads
base, m, cfg = old.base, old.m, old.cfg
OUT, RAW, PHASES = g.OUT, g.RAW, m.PHASES
encode = d.encode
LIMIT = 32_000_000


def check_equal(first, second):
    if encode(first) != encode(second):
        raise ValueError("Candidate, provenance or prior record changed")


def check_bands(first, second):
    """Keep tuple launch IDs as data, never as JSON object keys."""

    def ordered(band):
        loads.robust(band)
        return [
            {step: sorted(records.items()) for step, records in panel.items()} for panel in band
        ]

    check_equal(ordered(first), ordered(second))


def launch(key, spec, drawings, saved=None):
    name, j, drive, state, tooth, _ = g.address(*key)
    case = next(c for a, b, c in cfg.cases(key[2], tooth) if (a, b) == (drive, state))
    rig = m.Rig(name, m.p.assembly(name)[0], j)
    dt = (spec["panels"] | {g.STEP: g.earlier.STEPS[g.STEP]})[key[-1]]
    mode = dict(pitches=spec["pitches"], dt=dt)
    row = m.m.rows.launch(rig, case, mode, drive) if saved is None else saved
    m.m.rows.check(rig, case, mode, drive, row)
    return row, g.trial(key, row, spec, drawings[name]["moment_Da_A2"])


def control():
    """Trace every launch of the control and replay two earlier ones in the engine."""
    g.settings()
    _, spec, drawings, _, _, archived = old.prepare(g.earlier.MANIFEST, True)
    reference = two.verify_controls()
    w = g.REF
    done = 0
    for batch in archived:
        step, n, word, j = batch["key"]
        if w != word:
            continue
        for offset, x in enumerate(batch["records"]):
            key = (w, n * 8 + offset, j, step)
            _, score = launch(key, spec, drawings, x["result"])
            check_equal(score, reference[j][step][loads.CODE[key[1]]])
            if key in ((w, 0, 2, "5fs"), (w, 7, 2, "1.25fs")):
                again, _ = launch(key, spec, drawings)
                check_equal(again, x["result"])
                print("replayed", key, again["steps"], flush=True)
            done += 1
    if done != 1280:
        raise ValueError("Reference check incomplete")
    print("traced", done, flush=True)


def existing(stamp, simulate):
    info, spec, drawings, grids, jobs, _ = old.prepare(g.earlier.MANIFEST, simulate)
    doc = d.read(old.OUT, stamp)
    data = d.read(old.RAW, doc["archive"], old.LIMIT, packed=True)
    expected = old.evaluate(info, spec, drawings, grids, jobs, data)
    check_equal(doc, dict(**expected, archive=doc["archive"]))
    return spec, drawings[g.REF], data, info["kernels"]


def previous(test, pin, simulate):
    report = d.read(test.g.OUT, pin)
    info, selection = test.prepare(report["finalists"], simulate)
    data = d.read(test.g.TAPE, report["archive"], test.g.LIMIT, packed=True)
    check_equal(report, dict(**test.evaluate(info, selection, data), archive=report["archive"]))
    return report, test.g.join(report["drawings"], data, cfg.settings())


def prepare(pins, simulate):
    g.settings()
    if set(pins) != {"two", "eight", "steps"}:
        raise ValueError("Three earlier reports required")
    spec, ref, records, kernels = existing(pins["steps"], simulate)
    pair, a = previous(two, pins["two"], simulate)
    whole, b = previous(rim, pins["eight"], simulate)
    entries = g.nominations(pair, whole)
    words = g.roster(entries)
    drawings = {g.REF: ref}
    bands = {g.REF: two.verify_controls()}
    for doc, readings in ((pair, a), (whole, b)):
        check_equal(doc["kernels"], kernels)
        for w, item in doc["drawings"].items():
            check_equal(drawings.setdefault(w, item), item)
            check_bands(bands.setdefault(w, readings[w]), readings[w])
    if sorted(drawings) != words or sorted(bands) != words:
        raise ValueError("Wrong nominees")
    reused = g.reuse(words, records)
    jobs = g.jobs(words, reused)
    if not 405 <= sum(key[0] == g.REF for key in reused) <= 640 or len(jobs) + len(
        reused
    ) != 640 * len(words):
        raise ValueError("Missing historical records")
    for w in words:
        check_equal(m.p.assembly(w)[1], drawings[w])
    plan = dict(
        version="third-grid-1",
        protocol=g.PIN,
        sources=pins,
        driver=digest(Path(__file__)),
        reader=digest(Path(g.__file__)),
        kernels=kernels,
        entries=entries,
        drawings=drawings,
        reused=len(reused),
        prior=d.stamp(sorted(reused)),
        order=d.stamp(jobs),
        launches=len(jobs),
        full=len(words) * 640,
    )
    return plan, spec, drawings, jobs, bands, reused


def file_plan(pins, verify):
    plan = prepare(pins, False)[0]
    if g.PLAN.is_symlink() or g.PLAN.exists() != verify:
        raise ValueError("Create a new plan or check the original")
    base.search.src.write_once(g.PLAN, encode(plan), verify)
    check_equal(json.loads(g.PLAN.read_bytes()), plan)
    print(g.PLAN, digest(g.PLAN), plan["entries"], plan["launches"], plan["reused"], flush=True)


def restore(pin, simulate):
    doc = d.read(g.PLAN, pin)
    plan, spec, drawings, jobs, bands, prior = prepare(doc["sources"], simulate)
    check_equal(doc, plan)
    return dict(protocol=g.PIN, plan=pin), spec, drawings, jobs, bands, prior


def path(root, phase, key):
    g.address(*key)
    if phase not in PHASES or key[-1] != g.STEP or root.is_symlink() or (root / phase).is_symlink():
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
    info, spec, drawings, jobs, _, _ = restore(pin, True)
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
            if not i % 30 or i == len(jobs):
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


def evaluate(info, spec, drawings, jobs, bands, prior, rows):
    if jobs != g.jobs(sorted(drawings), prior):
        raise ValueError("Changed 1 fs mask")
    trials = {}
    counts = Counter()
    for key, saved in prior.items():
        _, score = launch(key, spec, drawings, saved)
        trials[key] = score
        counts[saved["status"]] += 1
    steps = 0
    for key, row in zip(jobs, rows, strict=True):
        check_equal(row, dict(key=list(key), result=row["result"]))
        raw = row["result"]
        _, score = launch(key, spec, drawings, raw)
        if key in trials:
            raise ValueError("Duplicate third-grid record")
        trials[key] = score
        steps += raw["steps"]
        counts[raw["status"]] += 1
    doc = d.read(g.PLAN, info["plan"])
    verdict = g.grade(doc["entries"], bands, trials)
    return dict(
        **info,
        **verdict,
        reused=len(prior),
        recorded=len(rows),
        repeated=len(rows),
        steps=steps,
        states=dict(counts),
        payload=d.stamp(rows),
    )


def archive(phase, root, pin, reserve):
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or p.exists() == fresh for p in (OUT, RAW)
    ):
        raise ValueError("Expected new destinations or both reports")
    info, spec, drawings, jobs, bands, prior = restore(pin, False)
    rows = m.common.read(RAW, LIMIT) if phase == "check" else collect(root, info, jobs)
    result = evaluate(info, spec, drawings, jobs, bands, prior, rows)
    if fresh:
        cfg.budget(RAW.parent, reserve, 2 * LIMIT)
        m.common.save(RAW, rows, LIMIT)
    check_equal(m.common.read(RAW, LIMIT), rows)
    outcome = dict(**result, archive=digest(RAW))
    base.search.src.write_once(OUT, encode(outcome), not fresh)
    check_equal(json.loads(OUT.read_bytes()), outcome)
    print(OUT, digest(OUT), outcome["qualified"], outcome["recorded"], flush=True)
