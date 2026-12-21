"""Grade frozen designer moves alongside the paired coordinate controls."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import coordinate_results as prior
import cycle_trials as tables
import numpy as np
import stress_choices as choices
import stress_fit as fit
import turn_results as exact
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_metrics as metrics
from nanollm.gears.tournament import fingerprint

panel = fit.panel


def predictions(folder, stage, rows):
    a = SimpleNamespace(stage=stage, reports=folder, dest=folder)
    cfg, _ = fit.settings(a)
    record = panel.read(choices.report(a))
    trained = panel.read(fit.report(a))
    meta = fit.plan(a, trained["plan"]["torch"])
    if (
        record["training"] != digest(fit.report(a))
        or record["protocol"] != fit.PIN
        or record["script"] != digest(Path(choices.__file__))
        or record["stage"] != stage
        or trained["plan"] != meta
        or trained["context"] != fingerprint(meta)
    ):
        raise ValueError("Changed experiment or training files")
    initial = panel.read(fit.initial.receipt(a))["fits"]
    names = set()
    for trial in fit.trials(cfg, initial, trained["context"]):
        k = trial["name"]
        names.add(k)
        fit.validate(a, cfg, trial, trained["fits"][k])
    models = {f"{m}.{e}" for m in cfg["designers"] for e in cfg["opponents"]}
    all_names = names | models
    if (
        set(trained["fits"]) != names
        or set(record["validation"]["all"]) != all_names
        or set(record["validation"]["tester"]) != models
    ):
        raise ValueError("Changed policy list")
    data = list(tables.rows(tables.read(choices.csv_path(a), record["choices"])))
    if (
        not data
        or set(data[0]) != {"id", "role", *all_names}
        or len(data) != ta.SIZES["validation"] + ta.SIZES["test"]
    ):
        raise ValueError("Unexpected study columns")
    registered = panel.read(folder / "full-states.json")["roles"]
    for role in ("test", "validation"):
        subset = [q for q in data if q["role"] == role]
        key = fingerprint([q["id"] for q in subset])
        if (
            len(subset) != ta.SIZES[role]
            or key != record["order"][role]
            or key != registered[role]["prompts"]["order"]
            or any(q[k] not in ta.CODES for k in all_names for q in subset)
        ):
            raise ValueError("Role, prompt order or code changed")
    return {
        k: metrics.picks(rows, {q["id"]: q[k] for q in data if q["role"] == "test"})
        for k in sorted(all_names)
    }


def compare_pairs():
    return [
        (f"{m}.conditional", f"{m}.{other}")
        for m in fit.game.MODES
        for other in ("uniform", "global", "oracle", "sft", "league")
    ] + [("spatial.conditional", "geometry.conditional")]


def check_inputs(a, stages):
    state = panel.read(a.reports / "full-states.json")["roles"]["test"]["prompts"]
    rows = store.load(a.cache, "test", "prompts", state).to_pylist()
    registered = {}
    for stage in stages:
        decisions = predictions(a.reports, stage, rows)
        baselines = prior.read(a.reports, stage, rows)
        if decisions.keys() & baselines.keys():
            raise ValueError("Non-unique player names")
        registered[stage] = decisions, baselines
    return rows, registered


def run(a):
    cfg = store.settings()["selection"]
    locked, registry = check_inputs(a, ("short", "full"))
    rows, reserved, _, _, _, _, data, work, records = exact.test_data(a)
    if list(rows) != locked:
        raise ValueError("Changed request order")
    failures = exact.assess_failures(rows, data, records)
    result = dict(
        protocol=fit.PIN,
        script=digest(Path(__file__)),
        metrics=digest(Path(metrics.__file__)),
        compare=digest(Path(exact.__file__)),
        labels=digest(a.reports / "full-test.json"),
        stages={},
    )
    for stage, (moves, controls) in registry.items():
        selected = {k: v for k, v in moves.items() if k.count(".") == 1}
        for mode in fit.game.MODES:
            for arm in ("sft", "league", "direct"):
                k = f"{mode}.{arm}"
                selected[k] = controls[k]
        source = dict(
            decisions=digest(a.reports / f"stress-{stage}.json"),
            controls=digest(a.reports / f"coordinates-{stage}.json"),
            panels={},
        )
        for group, idx in (("reserved", np.flatnonzero(reserved)), ("all", np.arange(len(rows)))):
            part = exact.panel_scores(
                rows, data, idx, selected, compare_pairs(), work, cfg, reasons=failures
            )
            game = exact.subset(rows, data, idx)
            part["seeds"] = {
                k: exact.compact(game, v[idx]) for k, v in moves.items() if k.count(".") == 2
            }
            source["panels"][group] = part
            main = part["paired"][0]
            print(stage, group, main["delivery"], main["perfect"], flush=True)
        result["stages"][stage] = source
    primary = result["stages"]["full"]["panels"]["reserved"]["paired"][0]
    result["joint_gain"] = bool(
        primary["delivery"]["interval"][0] > 0 and primary["perfect"]["fraction"]["interval"][0] > 0
    )
    panel.source.write_once(a.dest, result)
    print("joint gain", result["joint_gain"], digest(a.dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=store.menu.REPORTS)
    p.add_argument("--dest", type=Path, default=store.menu.REPORTS / "stress-evaluation.json")
    p.add_argument("--check-only", choices=("short", "full"), help="Read inputs and moves only")
    args = p.parse_args()
    if args.check_only:
        rows, registry = check_inputs(args, [args.check_only])
        print(len(rows), len(registry[args.check_only][0]), "test requests and learned policies")
    else:
        run(args)
