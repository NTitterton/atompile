"""Regenerate the search and require matching simulations in the opposite launch order."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

from atompile import cold_ring as h
from atompile.fetch import digest

from . import cut_order as old
from . import inspection_trials as earlier

f, c, s = h.f, h.c, h.s
search = old.search
encode = old.encode
PHASES = old.PHASES


def exclusions(cfg, names):
    """Start with the same rotation exclusions as Three Repairs, then extend them."""
    campaign = earlier.reference.earlier
    before, omitted = campaign.manifest()
    expected = cfg["sources"][str(campaign.x.PLAN)]
    if digest(campaign.x.PLAN) != expected or search.load(campaign.x.PLAN) != before:
        raise ValueError("Changed old campaign")
    past = {s.number(w) for w in omitted.classes}
    for turn in campaign.x.STAGES:
        target = campaign.x.nominal(turn)
        doc = search.load(target)
        tape = campaign.x.nominal(turn, raw=True)
        batch = search.raw(tape, campaign.LIMIT)
        words = [row[0] for row in batch]
        campaign.x.readings(words, batch)
        if (
            doc["turn"] != turn
            or doc["archive"] != digest(tape)
            or doc["words"] != h.g.stamp(words)
            or doc["drawings"] != len(words)
        ):
            raise ValueError("Changed three-turn exclusion list")
        past.update(map(h.cycle, words))
    past.update(map(h.cycle, names))
    if h.g.stamp(sorted(past)) != cfg["excluded_sha256"]:
        raise ValueError("Changed historical rotation ledger")
    return past, omitted.unbalanced


def trained():
    cfg = h.settings()
    words, flags = f.bank(cfg)
    report = f.describe(words, flags)
    past, blocked = exclusions(cfg, words)
    return report, past, blocked


def prepare(verify, fit_only=False):
    report, past, blocked = trained()
    if not verify and not fit_only:
        raise ValueError("Lock the fit before selecting new wheels")
    old.transfer(f.FIT, report, not verify)
    print(f.FIT, digest(f.FIT), report["count"], report["best_cold"], flush=True)
    return report, past, blocked


def draw(pin, verify):
    if f.FIT.is_symlink() or digest(f.FIT) != pin:
        raise ValueError("Supply published predictor")
    report, past, blocked = prepare(True)
    plan = h.plan(report, pin, past, blocked)
    old.transfer(h.PLAN, plan, not verify)
    print(h.PLAN, digest(h.PLAN), plan["common"], plan["same_orbit"], flush=True)
    return plan, past, blocked


def identity(pin):
    if h.PLAN.is_symlink() or digest(h.PLAN) != pin:
        raise ValueError("Use the published initial lists")
    plan, past, blocked = draw(search.load(h.PLAN)["fit"], True)
    cfg, controls = search.inputs()
    if (
        cfg["grids"][1:] != [[2, 2], [1, 1], [1, 1]]
        or cfg["intervals_fs"][1:] != [20, 5, 1.25]
        or search.paired.INTERVAL != 0.00125
    ):
        raise ValueError("Different launch estimates")
    head = dict(
        version="cold-ring-screen-1",
        plan=pin,
        protocol=f.PIN,
        study=search.header(),
        implementation=digest(Path(__file__)),
        reader=digest(Path(h.__file__)),
    )
    return plan, past, blocked, head, controls


def folder(root, phase, kind, arm):
    if phase not in PHASES or arm not in f.ARMS or kind not in c.WIDTH:
        raise ValueError("Unknown screen")
    path = root
    for item in (phase, kind, arm):
        if path.is_symlink():
            raise ValueError("Unexpected results link")
        path = path / item
    if path.is_symlink():
        raise ValueError("Unexpected arm link")
    return path


def batch(root, head, phase, kind, arm, index, words, calculate):
    path = folder(root, phase, kind, arm)
    if calculate is not None:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    name = f"{index:03d}.json"
    if len(words) != c.WIDTH[kind]:
        raise ValueError("Incomplete batch")
    reverse = phase == "repeat"
    if reverse:
        previous = old.block(folder(root, "measure", kind, arm), head, kind, arm, name, words)
    actual = old.block(path, head, kind, arm, name, words, calculate)
    if reverse and previous != actual:
        raise ValueError("Different trajectories under reversed launches")
    if calculate is not None:
        print(phase, kind, arm, index + 1, "batches", flush=True)
    return actual


def part(root, phase, study, kind, arm, data, calculate=None):
    plan, past, blocked, head, _ = study
    records = data[arm]
    groups = []

    def visit(i, words):
        return batch(root, head, phase, kind, arm, i, words, calculate)

    if kind == "screen":
        pool = {}
        ticket = []
        names = h.initial(plan, arm)
        for j in range(h.TRIALS // h.N):
            if j < len(names) // h.N:
                words = names[j * h.N : (j + 1) * h.N]
            else:
                draws = h.generation(plan, arm, past, blocked, pool, len(ticket))
                words = [row[0] for row in draws]
                ticket.append(draws)
            rows = visit(j, words)
            pool.update(c.read(words, rows, "screen"))
            groups.append(rows)
        records["lineage"] = ticket
    else:
        if kind != "refine":
            raise ValueError("Unknown step")
        names = [r[0] for r in records["screen"]]
        chosen = h.select(c.read(names, records["screen"], "screen"))
        for i in range(0, h.KEEP, h.REFINE):
            groups.append(visit(i // h.REFINE, chosen[i : i + h.REFINE]))
    records[kind] = [row for group in groups for row in group]
    if {x.name for x in folder(root, phase, kind, arm).iterdir()} != {
        f"{i:03d}.json" for i in range(len(groups))
    }:
        raise ValueError("Unexpected result files")


def traversal(root, phase, study, source=None, workers=None):
    plan, past, blocked, head, names = study
    data = {k: {} for k in f.ARMS}
    reverse = phase == "repeat"
    if source is not None:
        controls = search.controls(names)
    for kind in c.WIDTH:
        calculate = None
        if source is not None:
            step = 2 if kind == "screen" else 1
            grid = search.x.reduce_fields(source, step, step)

            def calculate(words, kind=kind, grid=grid):
                if kind == "screen":
                    return search.batch(1, words, grid, workers, controls, reverse)
                return old.fine.compute(words, grid, controls, workers, reverse)

        for arm in f.ARMS[::-1] if reverse else f.ARMS:
            part(root, phase, study, kind, arm, data, calculate)
        if {p.name for p in (root / phase / kind).iterdir()} != set(f.ARMS):
            raise ValueError("Unexpected arm")
    if {p.name for p in (root / phase).iterdir()} != set(c.WIDTH):
        raise ValueError("Unexpected phase")
    h.compare(plan, past, blocked, data)
    return data


def measure(phase, pin, root, fields, workers, reserve):
    if (
        phase not in PHASES
        or root.is_symlink()
        or fields.is_symlink()
        or root.resolve().is_relative_to(fields.resolve())
        or fields.resolve().is_relative_to(root.resolve())
        or type(workers) is not int
        or not 1 <= workers <= 8
        or (phase == "measure" and (root / "repeat").exists())
    ):
        raise ValueError("Use independent result and field folders in phase order")
    study = identity(pin)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    search.m.f.budget(root, reserve, 12 * h.LIMIT)
    if phase == "repeat":
        traversal(root, "measure", study)
    source = search.src.load(study[3]["study"]["fields"], fields)
    search.sim.native()
    search.x.reference()
    traversal(root, phase, study, source, workers)


def archive(phase, pin, root, reserve):
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or p.exists() == fresh for p in (h.TAPE, h.SELECTION)
    ):
        raise ValueError("Use fresh outputs or verify both files")
    study = identity(pin)
    plan, past, blocked, head, _ = study
    if phase == "check":
        data = search.raw(h.TAPE, h.LIMIT)
    else:
        if root.is_symlink() or {p.name for p in root.iterdir()} != set(PHASES):
            raise ValueError("Expected two independent traversals")
        data = traversal(root, "measure", study)
        if data != traversal(root, "repeat", study):
            raise ValueError("Changed launch observations")
    result = h.compare(plan, past, blocked, data)
    body = encode(data)
    if len(body) > h.LIMIT:
        raise ValueError("Unexpected archive size")
    if fresh:
        search.m.f.budget(h.TAPE.parent, reserve, 2 * h.LIMIT)
        search.src.write_once(h.TAPE, gzip.compress(body, mtime=0), False)
    if search.raw(h.TAPE, h.LIMIT) != data:
        raise ValueError("Different launch archive")
    report = dict(
        **head, **result, archive=digest(h.TAPE), payload=hashlib.sha256(body).hexdigest()
    )
    old.transfer(h.SELECTION, report, fresh)
    print(h.SELECTION, digest(h.SELECTION), report["launches"], report["proposals"], flush=True)
    return report
