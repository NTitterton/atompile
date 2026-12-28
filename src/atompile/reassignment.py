"""Reassign the 96 committed Motor answers using only three public AtomPile tables."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import comparison as c

TABLES = ("members", "panels", "measurements")
WIDTH = 6
EACH = 16
SAMPLES = 8192
SEED = 2731476
ORDER = ("driver", "follower", "span", "axial", "clock")


def grid(members, panels, measurements):
    """Match every answer to all installations of the same opening, preserving multiplicity."""
    ids = [f"assignment.{i:04}" for i in range(EACH * WIDTH)]
    builds = {}
    draws = {}
    cases = defaultdict(dict)
    for r in panels:
        index = r["id"], r["candidate"]
        if (
            index in builds
            or r["id"] not in ids
            or draws.setdefault(r["id"], r["installation"]) != r["installation"]
        ):
            raise ValueError("Missing or duplicate assignment identity")
        builds[index] = r
    for r in measurements:
        index = r["id"], r["candidate"]
        if index not in builds or r["case"] in cases[index]:
            raise ValueError("Duplicate or unrelated start")
        cases[index][r["case"]] = r
    readings = {k: c.recover(row, cases[k], True) for k, row in builds.items()}
    links = defaultdict(dict)
    for r in members:
        key = r["arm"], r["lane"]
        physical = r["id"], r["candidate"]
        if physical not in builds or key in links[r["id"]]:
            raise ValueError("Missing or duplicate assignment member")
        links[r["id"]][key] = physical
    lanes = [("assigned", j) for j in range(EACH)]
    keys = {("motor", 0), ("rule", 0), *lanes}
    if (
        len(draws) != len(ids)
        or len({tuple(sorted(d.items())) for d in draws.values()}) != len(ids)
        or any(set(links[k]) != keys for k in ids)
        or set(readings) != {key for items in links.values() for key in items.values()}
    ):
        raise ValueError("Incomplete assignment panel")

    def machine(i, k):
        b = builds[links[ids[i]][k]]["build"]
        return tuple(b[t] for t in ORDER)

    choices = []
    baseline = []
    for i, name in enumerate(ids):
        family = i % WIDTH
        lookup = links[name]
        if lookup["motor", 0] != lookup["assigned", i // WIDTH]:
            raise ValueError("Motor choice is not the original assigned lane")
        if any(
            machine(i, key) != machine(family + j * WIDTH, ("motor", 0))
            for j, key in enumerate(lanes)
        ):
            raise ValueError("Assignment crossed different openings or changed an edit")
        fixed = machine(i, ("rule", 0))
        if fixed[:2] != (0, 59) or fixed != machine(family, ("rule", 0)):
            raise ValueError("Changed fixed-cut reference")
        choices.append([readings[lookup[key]] for key in lanes])
        baseline.append(readings[lookup["rule", 0]])
    return np.asarray(choices), np.asarray(baseline)


def shuffle(scores):
    """Rows are installations. Column j represents answer j in that opening."""
    groups, n, m = scores.shape
    if (groups, n, m) != (WIDTH, EACH, EACH) or not np.isfinite(scores).all():
        raise ValueError("Expected six complete paired score matrices")
    rng = np.random.default_rng(SEED)
    row = np.arange(n)
    draws = np.empty(SAMPLES)
    for i in range(SAMPLES):
        draws[i] = sum(a[row, rng.permutation(n)].sum() for a in scores) / (groups * n)
    actual = float(np.diagonal(scores, axis1=1, axis2=2).mean())
    return dict(
        seed=SEED,
        draws=SAMPLES,
        mean=float(draws.mean()),
        interval=np.percentile(draws, [5, 95]).tolist(),
        at_least=int((draws >= actual - 1e-12).sum()),
    )


def evaluate(options, baseline):
    if options.shape != (WIDTH * EACH, EACH, 4, 4) or baseline.shape != (WIDTH * EACH, 4, 4):
        raise ValueError("Expected four starts for all assigned machines")
    chosen = options[np.arange(len(options)), np.arange(len(options)) // WIDTH]
    actual = c.measures(chosen)
    reference = c.measures(baseline)
    all_results = c.measures(options.reshape(-1, 4, 4))
    report = {}
    per_opening = [{} for i in range(WIDTH)]
    for key in ("score", "complete", "pass_rate", "mean_credit"):
        cells = all_results[key].reshape(EACH, WIDTH, EACH).transpose(1, 0, 2)
        observed = float(actual[key].mean())
        expected = float(cells.mean())
        report[key] = dict(
            motor=observed,
            expected=expected,
            delta=observed - expected,
            rule=float(reference[key].mean()),
        )
        if key == "score":
            report["permutation"] = shuffle(cells)
        for j, item in enumerate(per_opening):
            group = cells[j]
            value = float(np.diag(group).mean())
            item[key] = dict(
                motor=value,
                expected=float(group.mean()),
                delta=value - float(group.mean()),
                rule=float(reference[key][j::WIDTH].mean()),
            )
    report["by_opening"] = per_opening
    report["rule"] = c.paired_drive(actual, reference, c.plan("motor-league", "live")[2], True)
    return report


def summarize(db):
    """Call on a snapshot with the three assignment tables and no model dependencies."""

    def rows(name):
        for batch in db.batches(name, "assignment"):
            yield from batch.to_pylist()

    return evaluate(*grid(*(rows(k) for k in TABLES)))
