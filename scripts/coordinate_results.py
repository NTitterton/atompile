"""Compare frozen selector choices, holding each installation and feedback horizon fixed."""

from __future__ import annotations

import argparse
from pathlib import Path

import cycle_trials as tables
import numpy as np
import turn_results as exact
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_metrics as metrics
from nanollm.gears.tournament import fingerprint

panel = store.menu.panel
CONFIG = store.menu.CONFIG.with_name("placement-coordinates.json")


def read(root, name, rows):
    doc = panel.read(root / f"coordinates-{name}.json")
    if (
        doc["protocol"] != digest(CONFIG)
        or doc["stage"] != name
        or doc["script"] != digest(Path(__file__).with_name("coordinate_choices.py"))
        or doc["training"] != digest(root / f"coordinates-{name}-fits.json")
    ):
        raise ValueError("Changed predictor or settings")
    source = root / f"coordinates-{name}-choices.csv.gz"
    items = list(tables.rows(tables.read(source, doc["choices"])))
    cfg = panel.read(CONFIG)
    expected = {f"{k}.{step}" for k in cfg["variants"] for step in cfg["steps"]}
    expected.update({f"{key}.{seed}" for key in expected for seed in cfg["seeds"]})
    states = panel.read(root / "full-states.json")["roles"]
    for role in ("validation", "test"):
        block = doc["roles"][role]
        subset = [r for r in items if r["role"] == role]
        if (
            len(subset) != ta.SIZES[role]
            or len(subset) != block["requests"]
            or block["order"] != fingerprint([r["id"] for r in subset])
            or block["order"] != states[role]["prompts"]["order"]
            or set(block["poses"]) != expected
            or block["policies"] != len(expected)
            or set(subset[0]) != {"id", "role", *expected}
            or any(r[k] not in ta.CODES for r in subset for k in expected)
        ):
            raise ValueError("Unexpected arm or row")
    if len(items) != ta.SIZES["validation"] + len(rows):
        raise ValueError("Unexpected decision rows")
    test = [r for r in items if r["role"] == "test"]
    return {k: metrics.picks(rows, {v["id"]: v[k] for v in test}) for k in sorted(expected)}


def run(a):
    cf = panel.read(CONFIG)
    cfg = store.settings()["selection"]
    rows, take, original, _, _, short, long, work, t = exact.test_data(a)
    failures = exact.assess_failures(rows, long, t)
    pairs = cf["comparison"]["pairs"]
    report = dict(
        spec=digest(CONFIG),
        script=digest(Path(__file__)),
        metrics=digest(Path(metrics.__file__)),
        comparison=digest(Path(exact.__file__)),
        evidence=digest(a.reports / "full-test.json"),
        baseline=digest(a.reports / "full-choices.json"),
        models={},
    )
    for stage in cf["feedback"]:
        learned = read(a.reports, stage, rows)
        selected = {k: v for k, v in learned.items() if k.count(".") == 1}
        controls = cf["comparison"]["controls"]
        if selected.keys() & set(controls):
            raise ValueError("Incompatible study names")
        selected.update({k: original[k] for k in controls})
        # Both sets of test actions were registered before reading full-turn measurements.
        reports = {}
        for group, idx in [("reserved", np.flatnonzero(take)), ("all", np.arange(len(rows)))]:
            results = exact.panel_scores(
                rows,
                long,
                idx,
                selected,
                [*pairs, ["spatial.league", stage + ".league"]],
                work,
                cfg,
                reasons=failures,
            )
            game = exact.subset(rows, long, idx)
            results["seeds"] = {
                k: exact.compact(game, v[idx]) for k, v in learned.items() if k.count(".") == 2
            }
            if stage == "short":
                game = exact.subset(rows, short, idx)
                results["short_feedback"] = {
                    k: exact.compact(game, v[idx]) for k, v in selected.items()
                }
            reports[group] = results
            print(
                stage,
                group,
                [(v["right"], v["delivery"]["requests"]) for v in results["paired"]],
                flush=True,
            )
        report["models"][stage] = dict(
            choices=digest(a.reports / f"coordinates-{stage}.json"), results=reports
        )
    panel.source.write_once(a.dest, report)
    print(digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=store.menu.REPORTS)
    p.add_argument("--dest", type=Path, default=store.menu.REPORTS / "coordinates-evaluation.json")
    run(p.parse_args())
