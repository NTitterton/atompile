"""Separate the training approximation audit from the direct test of frozen policies."""

from __future__ import annotations

import argparse
from pathlib import Path

import cycle_trials as records
import fast_errors as audit
import log_surface as log
import numpy as np
import turn_results as score

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import turn_exam as exam
from nanollm.gears.tournament import fingerprint

panel, store, ta = score.panel, score.store, score.ta
PAIRS = [
    ["log.league", "original.league"],
    ["log.league", "log.sft"],
    ["original.league", "original.sft"],
    ["log.league", "short.league"],
    ["log.league", "full.league"],
    ["log.search", "original.search"],
]


def diagnostic(folder):
    source = Snapshot(folder, sha256=audit.TRAIN)
    estimated = audit.measure(source, log.read())
    original = panel.read(Path("reports/fast-cycle-play.json"))
    if (
        original["source"] != audit.TRAIN
        or original["estimates"] != digest(log.raw.RECEIPT)
        or original["script"] != digest(Path(audit.__file__))
        or original["settings"] != estimated["settings"]
        or estimated["settings"] != 27724
        or original["selection"]["first"]["delivery"] != estimated["selection"]["first"]["delivery"]
        or original["selection"]["oracle"]["delivery"]
        != estimated["selection"]["oracle"]["delivery"]
    ):
        raise ValueError("Different training diagnostic")
    return dict(
        plan=log.PIN,
        source=audit.TRAIN,
        estimates=digest(log.REPORT),
        script=digest(Path(__file__)),
        **estimated,
    )


def policies(root, menu, grids):
    cfg = store.settings()
    spec = log.protocol()
    proof = panel.read(root / "scan-fit.json")
    seeds = cfg["seeds"]
    if (
        proof["plan"] != log.PIN
        or proof["policy"] != digest(store.POLICY)
        or proof["prompts"] != digest(root / "full-states.json")
        or proof["source"]["scan_fit.py"] != digest(Path(__file__).with_name("scan_fit.py"))
        or tuple(proof["runs"]) != tuple(spec["comparisons"]["method"])
        or proof["runs"]["original"]["estimates"] != digest(log.raw.DEST)
        or proof["runs"]["log"]["estimates"] != digest(log.TABLE)
        or any((k["updates"], k["duels"]) != (2400, 1843200) for k in proof["runs"].values())
    ):
        raise ValueError("Different scan comparison")
    chosen = list(records.rows(records.read(root / "scan-choices.csv.gz", proof["csv"])))
    expected = set()
    controls = {}
    for name in grids:
        expected.add(name + ".search")
        for stage in ("sft", "league"):
            expected.add(name + "." + stage)
            expected.update(f"{name}.{stage}.{k}" for k in seeds)
    receipts = panel.read(root / "full-states.json")["roles"]
    for role in ("validation", "test"):
        block = [r for r in chosen if r["role"] == role]
        if (
            len(block) != ta.SIZES[role]
            or fingerprint([q["id"] for q in block]) != receipts[role]["prompts"]["order"]
            or any(
                set(r) != (expected | {"id", "role"}) or any(r[k] not in ta.CODES for k in expected)
                for r in block
            )
        ):
            raise ValueError("Incorrect decision order or method")
    if len(chosen) != ta.SIZES["validation"] + ta.SIZES["test"]:
        raise ValueError("Unexpected evaluation role")
    test = [r for r in chosen if r["role"] == "test"]
    results = {k: score.tm.picks(menu, {r["id"]: r[k] for r in test}) for k in sorted(expected)}
    q = [log.fe.encoding.parse(r["prompt"]) for r in menu]
    for name, grid in grids.items():
        if not np.array_equal(results[name + ".search"], grid.choose(q)):
            raise ValueError("Changed analytical choices")
        controls[name] = grid.predict(q)
    baselines, _ = score.original(root, cfg, menu)
    results.update({k: baselines[k] for k in ("short.league", "full.league")})
    return results, controls


def evaluate(a):
    menu = exam.questions()
    actions, controls = policies(a.reports, menu, {"original": log.raw.read(), "log": log.read()})
    rows, mask, _, _, _, _, direct, work, t = score.test_data(a)
    if tuple(menu) != rows:
        raise ValueError("Changed question order")
    why = score.assess_failures(rows, direct, t)
    methods = {k: v for k, v in actions.items() if k.count(".") == 1}
    stats = {}
    for name, idx in [("reserved", np.flatnonzero(mask)), ("all", np.arange(len(menu)))]:
        entry = score.panel_scores(
            rows, direct, idx, methods, PAIRS, work, store.settings()["selection"], reasons=why
        )
        game = score.subset(rows, direct, idx)
        entry["seeds"] = {
            k: score.compact(game, v[idx]) for k, v in actions.items() if k not in methods
        }
        entry["estimates"] = {
            k: audit.overview(
                [q["mesh"] for q in game.questions],
                ok[idx],
                delivery[idx],
                game.passed,
                game.delivery,
            )
            for k, (ok, delivery) in controls.items()
        }
        stats[name] = entry
        print(name, entry["paired"][0]["delivery"])
    return dict(
        plan=log.PIN,
        trained=digest(a.reports / "scan-fit.json"),
        comparator=digest(a.reports / "full-choices.json"),
        test=digest(a.reports / "full-test.json"),
        code={
            Path(k).name: digest(Path(k))
            for k in (__file__, score.__file__, audit.__file__, score.tm.__file__)
        },
        primary=PAIRS[0],
        results=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--training", action="store_true", help="Only check the 96000 earlier training grades"
    )
    p.add_argument("--snapshot", type=Path, default=Path("artifacts/experiments/cycle-play"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--cache", type=Path, default=store.CACHE)
    a = p.parse_args()
    if a.training:
        report = diagnostic(a.snapshot)
        out = a.reports / "log-cycle-play.json"
        print(report["all"]["total"])
        print(report["selection"])
    else:
        report = evaluate(a)
        out = a.reports / "scan-results.json"
    panel.source.write_once(out, report)
    print(digest(out))
