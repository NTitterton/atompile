"""Direct trial repeats on the selected Brake Tolerance starts, with no model loading."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import brake_steps as g
from atompile.fetch import digest

from . import tolerance_archive as data

base, m, cfg = data.service, data.service.m, data.service.cfg
OUT, RAW = g.OUT, g.RAW
LIMIT = 12_000_000
encode = g.d.encode
PHASES = m.PHASES


def prepare(pin, simulate):
    plan = g.settings()
    if pin != plan["manifest"]:
        raise ValueError("Require the filed Brake Tolerance reference")
    docs, h, _ = data.plans()
    drawings = g.bt.require(docs, h)
    spec = docs["service"]
    _, stamp = m.identity(simulate)
    if spec != cfg.settings() or stamp["kernels"] != docs["primary"]["kernels"]:
        raise ValueError("Simulation identity mismatch")
    for name, entry in drawings.items():
        if encode(m.p.assembly(name)[1]) != encode(entry):
            raise ValueError("Different drawing")
    raw = data.groups(docs)
    coverage = list(g.bt.coverage(g.bt.streams(raw, docs, drawings)))
    schedule = g.grid(coverage)
    jobs = g.jobs(*schedule)
    identity = dict(
        version=plan["version"],
        rules=g.PIN,
        archive_reused=pin,
        driver=digest(Path(__file__)),
        decisions=digest(Path(g.__file__)),
        original=g.d.stamp(raw),
        coverage=g.d.stamp(coverage),
        order=g.d.stamp(jobs),
        kernels=stamp["kernels"],
        steps_ps=g.STEPS,
        attempts=len(jobs),
    )
    return identity, spec, drawings, schedule, jobs, raw


def launch(key, spec, drawings, saved=None):
    name, j, drive, state, tooth, _ = g.truth(*key)
    if not isinstance(spec, dict) or name not in drawings:
        raise ValueError("Missing service or drawing")
    trial = next(c for a, b, c in cfg.cases(key[2], tooth) if (a, b) == (drive, state))
    rig = m.Rig(name, m.p.assembly(name)[0], j)
    mode = dict(pitches=spec["pitches"], dt=(spec["panels"] | g.STEPS)[key[-1]])
    row = m.m.rows.launch(rig, trial, mode, drive) if saved is None else saved
    m.m.rows.check(rig, trial, mode, drive, row)
    return row, g.grade_trial(key, row, spec, drawings)


def control(pin):
    stamp, spec, drawings, grids, _, raw = prepare(pin, True)
    reference = {tuple(x["key"]): x["records"] for x in raw}
    dispute = next(iter(grids[1]))
    # Include one historical speed start and one disputed start in both panel sizes.
    probes = [("uniform", 0, 2), dispute]
    for role, i, j in probes:
        for p in g.loads.PANELS:
            key = (role, i, j, p)
            row, answer = launch(key, spec, drawings)
            old = reference[p, i // 8, g.bt.NAMES[role], j][i % 8]
            if encode(row) != encode(old["result"]):
                raise ValueError("Original contact trajectory failed to reproduce")
            print(key, answer["steps"], answer["passed"], flush=True)
    print(stamp["order"], stamp["attempts"], flush=True)


def path(root, phase, key):
    g.truth(*key)
    if (
        phase not in PHASES
        or key[-1] not in g.STEPS
        or root.is_symlink()
        or (root / phase).is_symlink()
    ):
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
    _, result = launch(key, spec, drawings, current)
    return result["steps"]


def run(phase, root, pin, workers, reserve):
    if (
        phase not in PHASES
        or type(workers) is not int
        or not 1 <= workers <= 10
        or root.is_symlink()
        or (root / phase).is_symlink()
        or phase == PHASES[0]
        and (root / PHASES[1]).exists()
    ):
        raise ValueError("Use the two traversals in order")
    info, spec, drawings, _, jobs, _ = prepare(pin, True)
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


def evaluate(info, spec, drawings, grids, jobs, rows):
    answers = {}
    statuses = Counter()
    failed = Counter()
    steps = 0
    for k, data_row in zip(jobs, rows, strict=True):
        if (
            set(data_row) != {"key", "result"}
            or encode(data_row["key"]) != encode(k)
            or data_row["result"] is None
        ):
            raise ValueError("Wrong launch order")
        _, v = launch(k, spec, drawings, data_row["result"])
        statuses[v["status"]] += 1
        failed.update(v["failures"])
        steps += v["steps"]
        answers[k] = v["passed"]
    return dict(
        **info,
        **g.compare(*grids, answers),
        payload=g.d.stamp(rows),
        steps=steps,
        recorded=len(rows),
        repeated=len(rows),
        counts=dict(statuses),
        failed=dict(failed),
    )


def archive(phase, root, pin, reserve):
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or p.exists() == fresh for p in (OUT, RAW)
    ):
        raise ValueError("Need two new paths for record or the complete result")
    info, spec, drawings, grids, jobs, _ = prepare(pin, False)
    rows = m.common.read(RAW, LIMIT) if phase == "check" else collect(root, info, jobs)
    result = evaluate(info, spec, drawings, grids, jobs, rows)
    if fresh:
        cfg.budget(RAW.parent, reserve, 2 * LIMIT)
        m.common.save(RAW, rows, LIMIT)
    if encode(m.common.read(RAW, LIMIT)) != encode(rows):
        raise ValueError("Export changed")
    outcome = dict(**result, archive=digest(RAW))
    base.search.src.write_once(OUT, encode(outcome), not fresh)
    if json.loads(OUT.read_bytes()) != outcome:
        raise ValueError("Exported score differs")
    print(OUT, digest(OUT), result["remaining"], result["aligned"], flush=True)
