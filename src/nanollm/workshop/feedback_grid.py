"""Lock new placements and measure every relevant local contact twice."""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import fixed_tables
from atompile import load_feedback as api
from atompile.fetch import digest

from . import angle_tables as grid
from . import pair_trial_inputs as prior

a, c, f, s, t = grid.a, grid.c, grid.f, grid.s, grid.t
SPEC = Path("configs/load-feedback.json")
PIN = "765bf18954d149bba5015589ed1a0931ebf7bf6699a3694a09e18808db913090"
PLAN = Path("reports/load-feedback-plan.json")
TABLES = Path("reports/load-feedback-grid.json")
ROOT = Path("runs/load-feedback")
JOBS = api.JOBS


@lru_cache(maxsize=1)
def settings():
    cfg = s.verify_file(SPEC, PIN)
    existing = set(fixed_tables.OFFSETS)
    for v in api.g.OFFSETS.values():
        existing.update(v)
    radii = [(3 * x) ** 2 + y**2 for x, y in api.OFFSETS]
    if (
        cfg["prior"]["rules"] != prior.PIN
        or digest(prior.TRAIN) != cfg["prior"]["training"]
        or cfg["prior"]["fit"] != digest(Path("reports/pair-trial-fit.json"))
        or tuple(map(tuple, cfg["offsets_mA"])) != api.OFFSETS
        or existing.intersection(api.OFFSETS)
        or radii != [150**2] * 4 + [300**2] * 4
        or tuple((2 * x, 2 * y) for x, y in api.OFFSETS[:4]) != api.OFFSETS[4:]
        or tuple(cfg["phases_64"]) != api.PHASES
        or cfg["sites"] != api.SITES
        or cfg["questions"] != api.QUESTIONS
        or cfg["angles_per_phase"] != c.ANGLES
        or cfg["bands"] != api.BANDS
        or cfg["step"] != api.g.STEP
        or api.g.levels(cfg["first_load"], cfg["magnitudes"]) != api.LOADS
        or set(api.LOADS).intersection(
            (*c.torques("train"), *c.torques("test"), *fixed_tables.LOADS["test"])
        )
    ):
        raise ValueError("Inconsistent training, displacement or test loads")
    prior.settings()
    return cfg


def drafts():
    entries = {}
    for req, p in zip(prior.b.TRAIN, prior.feedback("train"), strict=True):
        if entries.setdefault(req.register, p.draft) != p.draft:
            raise ValueError("Different starting word for the same register")
    return [entries[i] for i in range(8)]


def plan():
    settings()
    f.check()
    bound = grid.bounds()
    assembly = [list(api.location(k)) for k in range(api.SITES)]
    headings = [api.angle(phase, j) for j in range(c.ANGLES) for phase in api.PHASES]
    if (
        min(v[0] for v in assembly) / 1000 < bound["span_A"]
        or len({tuple(x) for x in assembly}) != 64
        or headings != [(2 * k + 1) / 64 for k in range(512)]
    ):
        raise ValueError("Outside the coverage proof")
    return dict(
        version="load-feedback-plan-1",
        rules=PIN,
        drawings=drafts(),
        mountings=assembly,
        loads=list(api.LOADS),
        phases=list(api.PHASES),
        bound=bound,
        questions=api.QUESTIONS,
        scheduled=list(map(list, JOBS)),
        force=f.source(),
        earlier=prior.source(),
        modules=a.modules(api, grid, fixed_tables, s),
        engine=digest(Path(__file__)),
    )


def sealed(pin):
    old = s.verify_file(PLAN, pin)
    if old != plan():
        raise ValueError("Changed study or measurement code")
    return old


def controls(site, phase, draft):
    """Include one complete training drawing and three different physical words."""
    api.location(site)
    api.angle(phase, 0)
    api.g.read(draft)
    out = {}
    for k in range(4):
        j = (17 * site + 11 * phase + 64 * k) % 256
        x = site * 8 + phase * 2 + k
        digits = "".join(str(((x >> ((3 * i) % 9)) + i * i + 3 * i * k + k) % 4) for i in range(16))
        out[j] = draft if not k else digits
    return out


def measure(key, draft, reverse):
    site, phase = key
    lag = t.lag_grid()
    period = f.meshes()[0].follower.period
    loads = api.LOADS[::-1] if reverse else api.LOADS
    loc = (*api.location(site), 0)
    target = controls(site, phase, draft)
    samples = [None] * c.ANGLES
    checks = []
    for j in range(c.ANGLES)[:: -1 if reverse else 1]:
        angle = api.angle(phase, j)
        scope, curves = f.field(loc, angle, lag)
        row = f.interpolate(lag, curves, loads, period)
        samples[j] = scope, row[:, ::-1] if reverse else row
        if j in target:
            word = target[j]
            mesh = f.p.assembly(word)[0]
            positions = f.coords(mesh, loc, angle, lag)
            full = f.interpolate(lag, mesh.contacts(positions)[None], loads, period)[0]
            digits = api.q.digits(word)
            subset = c.ring.index(int(digits[i]) for i in scope)
            checks.append(dict(index=j, word=word, **f.compare(full, row[subset], 1)))
    data = api.Responses(
        site, phase, tuple(x for x, _ in samples), np.vstack([y for _, y in samples])
    )
    return data, sorted(checks, key=lambda x: x["index"])


def files(root, key):
    if key not in JOBS:
        raise ValueError("Unknown angular group")
    base = f"{key[0]:02d}-{key[1]}"
    return root / (base + ".bin"), root / (base + ".json"), root / (base + ".verified")


def read(root, key):
    path = files(root, key)[0]
    if path.is_symlink() or not path.is_file() or path.stat().st_size > api.LIMIT:
        raise ValueError("Missing measurements")
    return api.Responses.unpack(*key, path.read_bytes())


def stamp(key, pin, data, checks, draft):
    actual = controls(*key, draft)
    if [x["index"] for x in checks] != sorted(actual) or any(
        x["word"] != actual[x["index"]]
        or x["total"] != 36
        or x["maximum_ticks"] not in (0, 1)
        or not 0 <= x["different"] <= 36
        or not 0 <= x["stops"] <= 36
        or bool(x["different"]) != bool(x["maximum_ticks"])
        for x in checks
    ):
        raise ValueError("Unexpected direct controls")
    raw = data.pack()
    return dict(
        plan=pin,
        site=key[0],
        phase=key[1],
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        direct=checks,
        **data.info(),
    )


def work(job):
    root, key, draft, pin, reverse, reserve = job
    a.m.f.budget(root, reserve, api.LIMIT * 2)
    path, note, proof = files(root, key)
    data, checks = measure(key, draft, reverse)
    a.scan.write_once(path, data.pack(), reverse)
    report = stamp(key, pin, read(root, key), checks, draft)
    a.scan.write_once(note, a.WRITE(report), reverse)
    if reverse:
        a.scan.write_once(proof, digest(note).encode(), False)
    return key


def sweep(args, record):
    reverse = args.mode == "repeat"
    root = args.root
    if root.is_symlink() or reverse and not root.is_dir():
        raise ValueError("Use an isolated folder")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    a.m.f.budget(
        root, args.reserve_gb, api.LIMIT * (args.workers if reverse else args.end - args.start)
    )
    tasks = [
        (root, k, record["drawings"][k[0] % 8], args.plan, reverse, args.reserve_gb)
        for k in JOBS[args.start : args.end]
    ]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for i, key in enumerate(pool.map(work, tasks), 1):
            print(args.mode, i, len(tasks), *key, flush=True)


def collect(root, pin):
    setup = sealed(pin)
    if (
        root.is_symlink()
        or not root.is_dir()
        or set(root.iterdir()) != {p for k in JOBS for p in files(root, k)}
    ):
        raise ValueError("Incomplete collection")
    rows = []
    for key in JOBS:
        _, note, proof = files(root, key)
        if proof.is_symlink() or not proof.is_file() or proof.stat().st_size != 64:
            raise ValueError("No independent repeat")
        saved = s.verify_file(note, proof.read_text())
        report = stamp(key, pin, read(root, key), saved["direct"], setup["drawings"][key[0] % 8])
        if saved != report:
            raise ValueError("Different panel")
        rows.append(report)
    checks = [x for row in rows for x in row["direct"]]
    return dict(
        version="load-feedback-grid-1",
        plan=pin,
        rows=rows,
        readings=sum(x["readings"] for x in rows),
        omitted=sum(x["omitted"] for x in rows),
        clipped=sum(x["clipped"] for x in rows),
        bytes=sum(x["bytes"] for x in rows),
        direct=sum(x["total"] for x in checks),
        maximum_ticks=max(x["maximum_ticks"] for x in checks),
        differences=sum(x["different"] for x in checks),
    )
