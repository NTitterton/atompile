"""Freeze decisions for every 75-action policy before opening full-cycle test labels."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import turn_learn as fit
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import turn_policy as tp

panel = fit.panel
V1 = Path("runs/continuation/gpt-oss/test/self_play.json")
VALID = "full-validation-short.json"
CHOICES = "full-choices.json"


def read(a, role):
    if role not in ("validation", "test"):
        raise ValueError("Expected an evaluation role")
    proof = fit.receipts(a, "short")
    entry = proof["states"][role]
    rows = store.load(a.cache, role, "prompts", entry["prompts"]).to_pylist()
    ids = [r["id"] for r in rows]
    x = tp.Inputs.read(store.load(a.cache, role, "states", entry["states"]), ids)
    short = store.load(a.cache, role, "short", proof["short"][role]["short"])
    return rows, x, ta.unpack("short", short, ids)


def controls(short):
    n = len(short["passed"])
    return dict(
        short_delivery=short["delivery"].mean(-1).round(10).argmax(-1),
        short_league=short["league"].round(10).argmax(-1),
        center=np.full(n, ta.CODES.index("220")),
    )


def policy_choices(a, records, x, short, cfg):
    scores = {}
    decisions = controls(short)
    base, stats = tp.forecast(None, x)
    decisions["base"] = tp.preferred(base)
    scores["base"] = stats
    for arm in dict.fromkeys(r["arm"] for r in records.values()):
        prob = []
        for seed in cfg["seeds"]:
            name = f"{arm}.{seed}"
            network = fit.restore(a.out, records[name], cfg)
            p, meta = tp.forecast(network, x)
            decisions[name] = tp.preferred(p)
            scores[name] = meta
            prob.append(p.astype(np.float64))
        decisions[arm] = tp.preferred(np.mean(prob, axis=0))
    return decisions, scores


def results(trials, choices):
    rows = np.arange(len(choices))
    ok = trials["passed"][rows, choices]
    delivery = trials["delivery"][rows, choices]
    top, n = Counter(ta.CODES[k] for k in choices).most_common(1)[0]
    return dict(
        distinct=len(np.unique(choices)),
        popular=top,
        frequency=n,
        mean=float(delivery.mean()),
        utility=float(ta.utility(delivery).mean()),
        passes=int(ok.sum()),
        perfect=int(ok.all(-1).sum()),
        order=fingerprint([ta.CODES[k] for k in choices]),
    )


def short_check(a, decisions, short, scores):
    # Use a restricted set of keys. Preserve the same calculation after full runs finish.
    cfg = store.settings()
    include = ["center", "base", "short_delivery", "short_league"]
    for arm in fit.NAMES["short"]:
        include.extend([arm, *(f"{arm}.{s}" for s in cfg["seeds"])])
    summary = {k: results(short, decisions[k]) for k in include}
    return dict(
        source=digest(a.reports / fit.FITS["short"]),
        labels=digest(a.reports / "full-short.json"),
        states=digest(a.reports / "full-states.json"),
        role="validation",
        metrics=summary,
        logits={k: {j: round(v, 6) for j, v in scores[k].items()} for k in include if k in scores},
    )


def freeze(a):
    cfg = store.settings()
    records = fit.verify(a, a.stage)
    rows, x, short = read(a, "validation")
    choices, scores = policy_choices(a, records, x, short, cfg)
    baseline = short_check(a, choices, short, scores)
    if a.stage == "short":
        panel.source.write_once(a.dest or a.reports / VALID, baseline)
        for k, v in baseline["metrics"].items():
            print(k, v["mean"], v["perfect"], v["distinct"])
        return
    if baseline["metrics"] != panel.read(a.reports / VALID)["metrics"]:
        raise ValueError("A short-run decision changed")
    source = a.reports / "full-validation.json"
    entry = panel.read(source)
    if entry["protocol"] != digest(store.POLICY):
        raise ValueError("Different validation protocol")
    t = store.load(a.cache, "validation", "cycles", entry["roles"]["validation"]["cycles"])
    long = ta.unpack("cycles", t, [r["id"] for r in rows])
    metrics = {k: results(long, v) for k, v in choices.items()}
    members = [f"full.league.{s}" for s in cfg["seeds"]]
    deploy = max(members, key=lambda k: metrics[k]["mean"])
    # Test forecasts can now be computed without reading any full-cycle test outcome.
    test, x, short = read(a, "test")
    actions, forecast = policy_choices(a, records, x, short, cfg)
    if digest(a.v1) != cfg["selected"]:
        raise ValueError("Wrong prior decisions")
    original = {
        r["id"]: ta.CODES.index(r["moves"][0]) for r in panel.read(a.v1) if r["task"] == "drive"
    }
    if len(original) != len(test) or set(original) != {r["id"] for r in test}:
        raise ValueError("Wrong prior requests")
    actions["v1"] = np.array([original[r["id"]] for r in test])
    result = dict(
        protocol=digest(store.POLICY),
        script=digest(Path(__file__)),
        fits=digest(a.reports / fit.FITS["full"]),
        v1=digest(a.v1),
        validation=digest(source),
        selected=deploy,
        validation_scores=metrics,
        validation_logits=scores,
        test_logits=forecast,
        requests=[
            dict(id=r["id"], choices={k: ta.CODES[x[i]] for k, x in actions.items()})
            for i, r in enumerate(test)
        ],
    )
    target = a.dest or a.reports / CHOICES
    panel.source.write_once(target, result)
    print(deploy, metrics[deploy]["mean"], len(test), len(actions), digest(target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    fit.options(p)
    p.add_argument("stage", choices=fit.STAGES)
    p.add_argument("--dest", type=Path)
    p.add_argument("--v1", type=Path, default=V1)
    args = p.parse_args()
    fit.prepare()
    freeze(args)
