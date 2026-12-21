"""Fit matched controls for shared prompt components and prioritizing all-pass designs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import turn_learn as fit
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import turn_policy as tp
from nanollm.posttrain import turn_variation as variant
from nanollm.posttrain.encode import save

CONFIG = store.menu.CONFIG.with_name("turn-variation.json")
panel = fit.panel


def settings(a):
    cfg = store.settings()
    spec = panel.read(CONFIG)
    if (
        digest(store.POLICY) != spec["policy"]
        or spec["seeds"] != cfg["seeds"]
        or digest(a.reports / fit.FITS["short"]) != spec["baseline"]
        or digest(a.reports / "full-validation-short.json") != spec["validation_seen"]
        or spec["horizons"] != list(fit.STAGES)
        or spec["conditions"] != {"raw": 0, "half": 0.5, "swap": 1}
        or spec["objective"] != ["delivery", "pass"]
        or spec["steps"] != ["sft", "league"]
    ):
        raise ValueError("Changed experiment settings or prior observations")
    return cfg, spec


def plan(a, version=None):
    return dict(
        protocol=digest(CONFIG),
        stage=a.stage,
        torch=version or str(torch.__version__),
        parent=digest(a.reports / fit.FITS[a.stage]),
        script=digest(Path(__file__)),
        code=digest(Path(variant.__file__)),
    )


def supervised(a):
    proof = fit.receipts(a, a.stage)
    states, values = fit.get(a, a.stage)
    priority = {}
    for role in states:
        name = "short" if a.stage == "short" else "cycles"
        entry = proof["short" if a.stage == "short" else "train"][role][name]
        t = store.load(a.cache, role, name, entry)
        data = ta.unpack(name, t, t["id"].to_pylist())
        if not np.array_equal(data["delivery"], values[role].delivery):
            raise ValueError("Different outcomes")
        priority[role] = variant.Priority(values[role].delivery, data["passed"])
        if role == "train":
            fixed = variant.constants(values[role], data["passed"])
    return states, dict(delivery=values, **{"pass": priority}), fixed


def keys(spec):
    for treatment in spec["conditions"]:
        for goal in spec["objective"]:
            if (treatment, goal) == ("raw", "delivery"):
                continue
            for seed in spec["seeds"]:
                for step in spec["steps"]:
                    arm = f"{treatment}.{goal}.{step}"
                    yield f"{arm}.{seed}", arm, treatment, goal, seed, step


def report(a):
    return a.reports / ("variation-" + a.stage + "-fits.json")


def validate(row, cfg, identity, parent):
    for k, v in identity.items():
        if row[k] != v:
            raise ValueError("Incompatible arm")
    stage = "sft" if parent is None else "rl"
    curve = row["curve"]
    budget = ta.SIZES["train" if stage == "sft" else "play"]
    if (
        len(curve) != cfg[stage]["epochs"]
        or row["initial"] != (None if parent is None else parent["sha256"])
        or row["parameters"] != cfg["rank"] * (ta.N + ta.WIDTH)
        or not 0 < row["scale"] < 1e6
        or (parent and row["scale"] != parent["scale"])
    ):
        raise ValueError("Invalid schedule or continuation")
    for i, r in enumerate(curve, 1):
        if (
            r["epoch"] != i
            or r["updates"] * cfg["batch"] != budget
            or not np.isfinite(list(r.values())).all()
            or r.get("duels", 0) != (0 if stage == "sft" else cfg["rl"]["group"] * budget)
        ):
            raise ValueError("Unmatched training budget")


def summary(info, records, projection, fixed):
    epochs = [e for r in records.values() for e in r["curve"]]
    return dict(
        plan=info,
        context=fingerprint(info),
        projection=projection,
        constants=fixed,
        records=records,
        updates=sum(e["updates"] for e in epochs),
        duels=sum(e.get("duels", 0) for e in epochs),
    )


def verify(a):
    cfg, spec = settings(a)
    base = fit.verify(a, a.stage)
    doc = panel.read(report(a))
    info = plan(a, doc["plan"]["torch"])
    tag = fingerprint(info)
    records = {}
    for name, arm, which, goal, seed, step in keys(spec):
        parent = records[f"{which}.{goal}.sft.{seed}"] if step == "league" else None
        row = doc["records"][name]
        validate(row, cfg, dict(name=name, arm=arm, seed=seed, context=tag), parent)
        fit.restore(a.out, row, cfg)
        records[name] = row
    if summary(info, records, doc["projection"], doc["constants"]) != doc:
        raise ValueError("Stale or incomplete records")
    # Reference rows retain the exact context and name of their source checkpoints.
    for step in spec["steps"]:
        for seed in spec["seeds"]:
            records[f"raw.delivery.{step}.{seed}"] = base[f"{a.stage}.{step}.{seed}"]
    return records


def run(a):
    cfg, spec = settings(a)
    if a.verify:
        print(len(verify(a)), "policies checked including prior controls")
        return
    fit.verify(a, a.stage)
    info = plan(a)
    tag = fingerprint(info)
    folder = a.out / tag
    panel.source.write_once(folder / "plan.json", info)
    inputs, values, fixed = supervised(a)
    projection = variant.Projection.fit(inputs["train"])
    desc = dict(ratio=projection.ratio, mean_share=projection.mean_share, shares={})
    records = {}
    current = None
    for name, arm, which, goal, seed, step in keys(spec):
        if current != which:
            power = spec["conditions"][which]
            x = {k: projection.inputs(v, power) for k, v in inputs.items()}
            scale = x["train"].scale()
            desc["shares"][which] = projection.share(x["train"])
            current = which
        role = "train" if step == "sft" else "play"
        parent = records[f"{which}.{goal}.sft.{seed}"] if step == "league" else None
        identity = dict(name=name, arm=arm, seed=seed, context=tag)
        path = folder / (name + ".safetensors")
        log = folder / (name + ".json")
        if not log.exists():
            data = x[role], values[goal][role]
            if parent:
                network = fit.restore(a.out, parent, cfg)
                curve = list(tp.play(network, *data, cfg, seed, duel=True))
            else:
                network = tp.initialize(cfg, seed, scale)
                curve = list(tp.supervise(network, *data, cfg, seed))
            result = dict(
                **identity,
                initial=parent["sha256"] if parent else None,
                parameters=sum(v.numel() for v in network.parameters()),
                scale=scale,
                curve=curve,
            )
            validate(result, cfg, identity, parent)
            save(network.state_dict(), path)
            panel.source.write_once(log, dict(**result, sha256=digest(path)))
        row = panel.read(log)
        validate(row, cfg, identity, parent)
        if scale != row["scale"]:
            raise ValueError("Unexpected scale")
        records[name] = row
        print(name, row["curve"][-1]["train_delivery"], flush=True)
    doc = summary(info, records, desc, fixed)
    panel.source.write_once(report(a), doc)
    print(tag, len(verify(a)), doc["duels"], "additional matches", doc["updates"], "updates")


def options(p):
    fit.options(p)
    p.add_argument("stage", choices=fit.STAGES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(args.out.resolve().is_relative_to(v.resolve()) for v in (args.cache, args.reports)):
        p.error("Store learned weights separately")
    fit.prepare()
    run(args)
