"""Complete the two starts by two time steps on all three locked layouts."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears import balance, balance_trials, response
from nanollm.gears.tournament import fingerprint, save

PARENT = Path("examples/backdrive/matched.json.gz")
ROOT = Path("runs/track-stability")
EXTRA = Path("examples/backdrive/stability.json.gz")
REPORT = Path("reports/track-stability.json")
MODES = ("warm", "half", "rest", "rest_half")


def grid(cfg):
    trial = balance_trials.schedule(cfg, "test")
    fresh = [r for r in trial if r["mode"] == "warm"]
    if [c["index"] for c in fresh] != list(range(48)):
        raise ValueError("Different matched installations")
    return fresh, {(r["mode"], r["index"]): i for i, r in enumerate(trial)}


def extra(cfg):
    base, mapping = grid(cfg)
    for name in MODES[1:]:
        if name == "rest_half":
            scenario = dict(
                cfg, condition=dict(cfg["condition"], step_ps=cfg["condition"]["step_ps"] / 2)
            )
            mode = "rest"
        else:
            scenario = cfg
            mode = name
        yield (
            name,
            scenario,
            [dict(r, mode=mode) for r in base if (name, r["index"]) not in mapping],
        )


def summarize(report, original, data):
    if data["parent"] != digest(PARENT) or data["report"] != digest(balance.REPORT):
        raise ValueError("Different earlier settings or measurements")
    cfg = report["config"]
    programs = report["test"]["programs"]
    baseline, existing = grid(cfg)
    table = {
        (m, i): {key: original["test"][key][n] for key in programs}
        for (m, i), n in existing.items()
    }
    counts = {}
    for mode, _, cases in extra(cfg):
        groups = data["measurements"][mode]
        if set(groups) != set(programs) or any(len(rows) != len(cases) for rows in groups.values()):
            raise ValueError("Incomplete motion grid")
        counts[mode] = balance_trials.numbers(groups)
        for i, case in enumerate(cases):
            table[mode, case["index"]] = {key: rows[i] for key, rows in groups.items()}
    results = {}
    for label, p in programs.items():
        metrics = {}
        rows = {}
        for mode in MODES:
            cf = cfg
            if mode == "rest_half":
                cf = dict(
                    cfg, condition=dict(cfg["condition"], step_ps=cfg["condition"]["step_ps"] / 2)
                )
            conditions = [dict(c, mode="rest" if mode == "rest_half" else mode) for c in baseline]
            records = [table[mode, i][label] for i in range(48)]
            rows[mode] = balance_trials.scores(cf, {label: p}, conditions, {label: records})[label]
            metrics[mode] = balance_trials.performance(rows[mode])
        if metrics["warm"] != report["test"]["results"][label]["warm"]:
            raise ValueError("Changed original results")
        full = {
            m: [i for i, r in enumerate(items) if all(r["passes"])] for m, items in rows.items()
        }
        stable = sorted(set.intersection(*(set(v) for v in full.values())))
        change = {}
        for a, b in (("warm", "half"), ("rest", "rest_half")):
            paired = [
                (x, y)
                for r, s in zip(rows[a], rows[b], strict=True)
                for x, y in zip(r["passes"], s["passes"], strict=True)
            ]
            change[a] = dict(
                lost=paired.count((1, 0)),
                gained=paired.count((0, 1)),
                common=sorted(set(full[a]) & set(full[b])),
            )
        results[label] = dict(measures=metrics, passed_at=full, step=change, stable=stable)
    return dict(
        version="matched-track-resolution-v1",
        parent=data["parent"],
        payload=fingerprint(data),
        added=counts,
        results=results,
    )


def main(args):
    report = response.read(balance.REPORT)
    original = balance_trials.restore(PARENT, report)
    cfg = report["config"]
    if args.portable:
        with gzip.open(EXTRA, "rt") as stream:
            data = json.load(stream)
    else:
        if balance_trials.run(response.STUDY, cfg, 0) != report:
            raise ValueError("Different native experiment")
        source = dict(
            parent=digest(PARENT), report=digest(balance.REPORT), code=digest(Path(__file__))
        )
        if not args.verify:
            save(ROOT / "protocol.json", source)
        if response.read(ROOT / "protocol.json") != source:
            raise ValueError("Different numerical follow-up")
        measurements = {}
        for mode, scenario, cases in extra(cfg):
            measurements[mode], _ = balance_trials.evaluate(
                scenario,
                mode,
                ROOT,
                report["test"]["programs"],
                cases,
                0 if args.verify else args.workers,
            )
        data = dict(**source, measurements=measurements)
    summary = summarize(report, original, data)
    if args.verify or args.portable:
        if summary != response.read(REPORT):
            raise ValueError("Changed sensitivity summary")
    else:
        save(REPORT, summary)
    if args.verify:
        if EXTRA.exists():
            with gzip.open(EXTRA, "rt") as stream:
                if json.load(stream) != data:
                    raise ValueError("Archive differs")
        else:
            temp = EXTRA.with_suffix(".partial")
            raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
            temp.write_bytes(gzip.compress(raw, mtime=0))
            temp.rename(EXTRA)
    for k, v in summary["results"].items():
        print(k, [v["measures"][m]["all_four"] for m in MODES], v["stable"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--portable", action="store_true")
    main(p.parse_args())
