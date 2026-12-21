"""Grade the fixed contact and coordinate policies on the same complete cycles."""

from __future__ import annotations

import argparse
from pathlib import Path

import field_records as records
import numpy as np
import turn_results as exact

from atompile.fetch import digest
from nanollm.gears import disjoint as dj
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_metrics as tm

store = records.store
panel = records.panel
OUTPUT = "field-evaluation.json"


def decisions(frozen, rows):
    return {name: tm.picks(rows, {q["id"]: q[name] for q in frozen}) for name in records.names()}


def score(game, decisions, pairs, mask, work, reasons, cfg):
    if (
        mask.shape != game.passed.shape[:2]
        or mask.dtype != np.bool_
        or tuple(decisions) != tuple(records.names())
        or not all(mask[tm.choices(game, choice)].all() for choice in decisions.values())
        or not np.array_equal(game.passed, ~np.logical_or.reduce(list(reasons.values())))
    ):
        raise ValueError("Missing or forbidden placements, or unexplained failure")
    fits = {k: v for k, v in decisions.items() if k.count(".") == 1}
    outcomes = tm.Panel.create(game, cfg, work=work)
    meshes = np.asarray([q["mesh"] for q in game.questions])
    by_mesh = {}
    for mesh in sorted(set(meshes)):
        idx = np.flatnonzero(meshes == mesh)
        part = ta.Game(tuple(game.questions[i] for i in idx), game.delivery[idx], game.passed[idx])
        by_mesh[str(mesh)] = dict(
            baselines=tm.baseline(part, allowed=mask[idx]),
            policies={
                name: dict(
                    **exact.compact(part, codes[idx]),
                    failures={label: int(r[idx, codes[idx]].sum()) for label, r in reasons.items()},
                )
                for name, codes in fits.items()
            },
        )
    return dict(
        baselines=tm.baseline(game, allowed=mask),
        cells=[[*k, len(v)] for k, v in outcomes.groups.items()],
        scores={k: outcomes.summary(v) for k, v in fits.items()},
        paired=[dict(left=a, right=b, **outcomes.compare(fits[a], fits[b])) for a, b in pairs],
        by_mesh=by_mesh,
        seeds={k: exact.compact(game, v) for k, v in decisions.items() if k not in fits},
    )


def run(a):
    spec = records.source.recipe()
    cfg = store.settings()["selection"]
    pairs = [spec["primary"], *spec["secondary"]]
    # Recheck both sets of predictions, the static grid and the original controls
    # before allowing any long test measurements to enter the calculation.
    frozen = {k: records.read(a.reports, k) for k in spec["stages"]}
    grid = records.source
    grid.check(grid.DEST, a.reports / grid.REPORT.name)
    questions = dj.exam.questions()
    seven = dj.questions()
    choices = {
        k: dict(test=decisions(d["test"], questions), disjoint=decisions(d["disjoint"], seven))
        for k, d in frozen.items()
    }
    rows, take, _, _, _, _, long, work, motions = exact.test_data(a)
    indices = np.flatnonzero(take)
    if tuple(questions) != rows or len(indices) != len(seven):
        raise ValueError("Changed test questions")
    reasons = exact.assess_failures(rows, long, motions)
    all_rows = np.arange(len(rows))
    all_game = exact.subset(rows, long, all_rows)
    groups = {
        "reserved": (indices, exact.subset(rows, long, indices)),
        "all": (all_rows, all_game),
        "disjoint": (indices, dj.subset(all_game, seven)),
    }
    if [r["id"] for r in seven] != [rows[i]["id"] for i in indices]:
        raise ValueError("Different ordering of restricted menu and measurements")
    report = dict(
        protocol=grid.PIN,
        grid=digest(grid.DEST),
        menu=dj.PIN,
        test=digest(a.reports / "full-test.json"),
        policy=digest(store.POLICY),
        primary=dict(stage="full", panel="reserved", pair=spec["primary"]),
        bootstrap={k: cfg[k] for k in ("seed", "draws", "percentiles")},
        code={
            Path(m).name: digest(Path(m))
            for m in (__file__, exact.__file__, tm.__file__, dj.__file__, records.__file__)
        },
        models={},
    )
    for stage, methods in choices.items():
        results = {}
        for name, (idx, game) in groups.items():
            if name == "disjoint":
                selected = methods["disjoint"]
                allowed = dj.mask(game.questions)
            else:
                selected = {key: v[idx] for key, v in methods["test"].items()}
                allowed = np.ones(game.passed.shape[:2], bool)
            result = score(
                game,
                selected,
                pairs,
                allowed,
                {k: v[idx] for k, v in work.items()},
                {k: v[idx] for k, v in reasons.items()},
                cfg,
            )
            results[name] = result
            print(stage, name, result["paired"][0]["delivery"], flush=True)
        report["models"][stage] = dict(
            choices=digest(a.reports / f"field-{stage}.json"), results=results
        )
    dest = a.dest or a.reports / OUTPUT
    panel.source.write_once(dest, report)
    print(digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=store.menu.REPORTS)
    p.add_argument("--dest", type=Path)
    run(p.parse_args())
