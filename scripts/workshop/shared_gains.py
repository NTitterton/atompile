"""Repeat every start of all field improvements with direct contact."""

from __future__ import annotations

import gzip
from argparse import ArgumentParser
from pathlib import Path

from atompile import shared_gains as game
from atompile.fetch import digest
from nanollm.workshop import inspection_checks as solver

save = solver.s.src.write_once
encode = solver.encode
BLOCK = 16
MAX = 16_000_000


def blocks(keys):
    if len(keys) != len(set(keys)) or not keys or len(keys) % BLOCK:
        raise ValueError("Each direct launch belongs to one complete block")
    return {f"gains-{i // BLOCK:04d}.json": keys[i : i + BLOCK] for i in range(0, len(keys), BLOCK)}


def checked(plan, pin, live):
    config = game.settings()
    if game.c.write(plan) != game.c.write(game.roster(True)):
        raise ValueError("Changed selection")
    _, base = solver.m.identity(live)
    prior = game.c.bound(game.PRIOR, config["sources"][str(game.PRIOR)])
    if prior["base"] != base:
        raise ValueError("Changed direct contact reference")
    return dict(
        version="shared-gains-1",
        plan=pin,
        protocol=game.PIN,
        code=digest(Path(game.__file__)),
        runner=digest(Path(__file__)),
        solver=digest(Path(solver.__file__)),
        reference=base,
    )


def overlap(data, keys):
    # This diagnostic reuses all 32 field panels, including the two prior inspection controls.
    cfg = game.settings()
    ref = game.c.bound(game.PRIOR, cfg["sources"][str(game.PRIOR)])
    path = solver.raw(game.PRIOR)
    old = solver.s.raw(path, solver.LIMIT)
    if ref["archive"] != digest(path) or ref["payload"] != game.p.game.stamp(old):
        raise ValueError("Different prior direct contacts")
    original = {(w, i): [w, i, *v] for w, i, *v in old}
    if len(original) * 2 != ref["recorded"] or len(original) != len(old):
        raise ValueError("Missing original measurements")
    shared = sorted(set(original).intersection(keys))
    current = dict(zip(keys, data, strict=True))
    if not shared or any(encode(original[k]) != encode(current[k]) for k in shared):
        raise ValueError("Direct control failed")
    return [list(k) for k in shared]


def measure(a, plan, meta):
    root = a.root
    reverse = solver.old.require(root, a.phase, a.workers)
    todo = blocks(game.keys(plan))
    if reverse and {t.name for t in (root / "measure").iterdir()} != set(todo):
        raise ValueError("Finish every launch before repeating")
    out = solver.old.directory(root, a.phase, a.reserve_gb)
    if not {t.name for t in out.iterdir()}.issubset(todo):
        raise ValueError("Extra block")
    header = game.p.game.stamp(meta)
    for j, label in enumerate(reversed(todo) if reverse else todo, 1):
        path = out / label
        batch = todo[label]
        if not path.exists():
            solver.m.f.budget(root, a.reserve_gb, 2 * solver.LIMIT)
            data = solver.solve(batch, a.workers, reverse)
            save(path, encode(dict(header=header, readings=data)), False)
        current = solver.read_block(path, header, batch, True)
        if reverse and encode(current) != encode(
            solver.read_block(root / "measure" / label, header, batch, True)
        ):
            raise ValueError("Different direct contacts")
        print(a.phase, j, "of", len(todo), "blocks", j * BLOCK * 2, "integrations", flush=True)


def collect(root, keys, meta):
    todo = blocks(keys)
    if (
        root.is_symlink()
        or {t.name for t in root.iterdir()} != set(solver.m.PHASES)
        or any(
            (root / k).is_symlink() or {t.name for t in (root / k).iterdir()} != set(todo)
            for k in solver.m.PHASES
        )
    ):
        raise ValueError("Incomplete repeated trials")
    rows = []
    header = game.p.game.stamp(meta)
    for label, batch in todo.items():
        same = [solver.read_block(root / k / label, header, batch, True) for k in solver.m.PHASES]
        if len(same) != 2 or encode(same[0]) != encode(same[1]):
            raise ValueError("Changed direct measurement")
        rows.extend(same[0])
    return rows


def archive(a, plan, meta):
    out = game.OUT
    writing = solver.old.destination(out, a.phase)
    path = solver.raw(out)
    keys = game.keys(plan)
    rows = solver.s.raw(path, MAX) if a.phase == "check" else collect(a.root, keys, meta)
    if len(rows) != len(keys):
        raise ValueError("Unexpected trajectory count")
    measurements = solver.direct_bits(keys, rows)
    controls = overlap(rows, keys)
    score = game.comparison(plan, measurements)
    steps = sum(t["result"]["steps"] for r in rows for t in r[2:])
    raw = encode(rows)
    if len(raw) > MAX:
        raise ValueError("Excessive data")
    if writing:
        solver.m.f.budget(out.parent, a.output_reserve_gb, 2 * MAX)
        save(path, gzip.compress(raw, compresslevel=6, mtime=0), False)
    if encode(solver.s.raw(path, MAX)) != raw:
        raise ValueError("Changed archive")
    count = 2 * len(keys)
    report = dict(
        **meta,
        recorded=count,
        repeated=count,
        payload=game.p.game.stamp(rows),
        controls=controls,
        steps=steps,
        results=score,
    )
    solver.old.save(out, report, writing)
    print("shared", score["confirmed"], "strict", score["strict"], "steps", steps, flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "phase",
        choices=("plan", "review", "inputs", "measure", "repeat", "record", "verify", "check"),
    )
    p.add_argument("--plan")
    p.add_argument("--root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--reserve-gb", type=float, default=12)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.phase in ("plan", "review"):
        writing = a.phase == "plan"
        if writing:
            solver.m.f.budget(game.PLAN.parent, a.output_reserve_gb, MAX)
        candidate = game.roster(not writing)
        save(game.PLAN, encode(candidate), not writing)
        print(
            digest(game.PLAN),
            candidate["starts"],
            candidate["measurements"],
            candidate["counts"]["all_fields"],
        )
        return
    if not a.plan or (a.phase not in ("check", "inputs") and not a.root):
        p.error("Provide the plan SHA-256 and a separate work directory for measurements")
    plan = game.load(a.plan)
    meta = checked(plan, a.plan, a.phase in solver.m.PHASES or a.phase == "inputs")
    if a.phase == "inputs":
        solver.control(False)
        print(game.p.game.stamp(meta), len(blocks(game.keys(plan))), flush=True)
    elif a.phase in solver.m.PHASES:
        measure(a, plan, meta)
    else:
        archive(a, plan, meta)


if __name__ == "__main__":
    main()
