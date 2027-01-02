"""Run all 16 ways to fill two teeth and reproduce a previous field measurement."""

from __future__ import annotations

import sys
from pathlib import Path

from atompile import play_brakes as game
from atompile.fetch import digest

from . import brake_fields as f

d = game.d
CONTROL = "c4edb795d9f3fe1cae18224a96552e5f0e81873b2189280c541db7658cae0936"


def sources():
    previous = d.read(d.CONTROL, CONTROL)
    if previous["code"] != f.source() or game.STEPS != f.STEPS:
        raise ValueError("Use the original indexed simulator")
    modules = [Path(m.__file__) for m in (game, game.duel)]
    modules.extend([Path(__file__), Path("scripts/workshop/play_brakes.py")])
    return dict(
        previous["code"],
        calibration=CONTROL,
        index=digest(f.search.src.REPORT),
        **{v.resolve().relative_to(Path.cwd()).as_posix(): digest(v) for v in modules},
    )


def sweep(choices, fields, fine, reverse):
    results = {k: {} for k in choices}
    inc = -1 if reverse else 1
    order = (2, 1) if fine else (2,)
    for n in order[::inc]:
        grid = f.search.x.reduce_fields(fields, n, n)
        steps = game.STEPS[1:] if n == 1 else game.STEPS[:1]
        print("reverse" if reverse else "first", *steps, file=sys.stderr, flush=True)
        for name in choices[::inc]:
            params = f.search.x.params(name, rebuild=True)
            block = grid.prepare(name)
            for step in steps[::inc]:
                raw = f.evaluate(name, block, params, step, reverse)
                results[name][step] = game.score.receiver(raw).pack()
            del block
        del grid
    return results


def simulate(proposal, path, fine):
    d.settings()
    source = sources()
    previous = d.read(d.CONTROL, CONTROL)
    raw = d.read(d.archive(d.CONTROL), previous["archive"], packed=True)
    fields = f.fields(path)
    choices = d.choices(proposal["drawing"])
    names = list(dict.fromkeys([d.REFERENCE, *choices]))
    records = sweep(names, fields, fine, False)
    for k, entry in records[d.REFERENCE].items():
        if game.score.receiver(f.unpack(raw[d.REFERENCE][k])).pack() != entry:
            raise ValueError("Uniform control differs from Five Brakes")
    if records != sweep(names, fields, fine, True):
        raise ValueError("Two traversals disagree")
    return game.report(proposal, {q: records[q] for q in choices}, source, fine)
