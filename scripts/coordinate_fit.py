"""Train a placement network on every offered action from each fitting prompt."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import check_coordinates as checks
import torch
import turn_learn as fit
import turn_store as store
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears import coordinate_inputs as coords
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import coordinate_policy as model
from nanollm.posttrain import encode, learn
from nanollm.posttrain import turn_policy as game

ROOT = Path("runs/placement-coordinates")
panel = fit.panel


def receipt(a):
    return a.reports / f"coordinates-{a.stage}-fits.json"


def metadata(a, version=None):
    log = panel.read(a.reports / checks.AUDIT)
    if (
        log["config"] != digest(checks.CONFIG)
        or log["code"] != digest(Path(coords.__file__))
        or log["states"] != digest(a.reports / "full-states.json")
        or log["requests"] != 10944
        or log["placements"] != 820800
        or log["script"] != digest(Path(checks.__file__))
    ):
        raise ValueError("Audit the addresses first")
    label = "short" if a.stage == "short" else "train"
    return dict(
        config=log["config"],
        inputs=digest(a.reports / checks.AUDIT),
        stage=a.stage,
        feedback=digest(a.reports / f"full-{label}.json"),
        torch=version or str(torch.__version__),
        code={
            Path(p).name: digest(Path(p))
            for p in (
                __file__,
                model.__file__,
                encode.__file__,
                learn.__file__,
                game.__file__,
                fit.__file__,
                store.__file__,
                ta.__file__,
            )
        },
    )


def restored(folder, row, cfg):
    file = folder / row["context"] / (row["name"] + ".safetensors")
    if digest(file) != row["sha256"]:
        raise ValueError("Wrong model weights")
    weights = load_file(file)
    network = model.Network(cfg, row["variant"], row["seed"])
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("Expected finite float32 weights")
    network.load_state_dict(weights, strict=True)
    if network.state is not None and network.scale.item() <= 0:
        raise ValueError("Missing supervised normalization")
    if row["parameters"] != sum(v.numel() for v in network.parameters()):
        raise ValueError("Unexpected fit dimensions")
    return network


def tasks(cfg, tag):
    for variant in cfg["variants"]:
        for seed in cfg["seeds"]:
            for step in cfg["steps"]:
                yield dict(
                    context=tag,
                    name=f"{variant}.{step}.{seed}",
                    variant=variant,
                    step=step,
                    seed=seed,
                )


def validate(cfg, row, job, parent):
    if any(row[k] != v for k, v in job.items()) or row["initial"] != (
        parent["sha256"] if parent else None
    ):
        raise ValueError("Changed treatment or supervision")
    s = cfg["optimization"]
    step = job["step"]
    n = ta.SIZES["train" if step == "sft" else "play"]
    if len(row["curve"]) != s["epochs"]:
        raise ValueError("Training unfinished")
    for i, q in enumerate(row["curve"], 1):
        if (
            q["epoch"] != i
            or q["updates"] * s["batch"] != n
            or not all(math.isfinite(v) for v in q.values())
            or q["samples"] != n * s["group"] * (step != "sft")
            or q["duels"] != n * s["group"] * (step == "league")
            or not 0 <= q["current_prompts"] <= n * (step == "league")
        ):
            raise ValueError("Unmatched training budgets")


def summary(meta, rows):
    stats = [e for r in rows.values() for e in r["curve"]]
    return dict(
        plan=meta,
        context=fingerprint(meta),
        fits=rows,
        updates=sum(s["updates"] for s in stats),
        duels=sum(s["duels"] for s in stats),
        samples=sum(s["samples"] for s in stats),
    )


def start(job, rows):
    key = job["variant"] + ".sft." + str(job["seed"])
    return None if job["step"] == "sft" else rows[key]


def verify(a):
    cfg = checks.settings()
    report = panel.read(receipt(a))
    meta = metadata(a, report["plan"]["torch"])
    records = {}
    for job in tasks(cfg, fingerprint(meta)):
        row = report["fits"][job["name"]]
        validate(cfg, row, job, start(job, records))
        restored(a.out, row, cfg)
        records[job["name"]] = row
    if report != summary(meta, records):
        raise ValueError("Inconsistent fitting receipt")
    return records


def inputs(a, variant, role, states=None):
    mode = checks.settings()["variants"][variant]
    section = fit.receipts(a, a.stage)["states"][role]
    rows = store.load(a.cache, role, "prompts", section["prompts"]).to_pylist()
    ids = [r["id"] for r in rows]
    if mode["states"] and states is None:
        t = store.load(a.cache, role, "states", section["states"])
        states = game.Inputs.read(t, ids).hidden
    return ids, model.Batch.read(rows, states if mode["states"] else None, mode)


def train(a):
    cfg = checks.settings()
    meta = metadata(a)
    tag = fingerprint(meta)
    folder = a.out / tag
    panel.source.write_once(folder / "plan.json", meta)
    states, feedback = fit.get(a, a.stage)
    print(tag, flush=True)
    current = None
    records = {}
    for job in tasks(cfg, tag):
        variant, step, name = job["variant"], job["step"], job["name"]
        path = folder / (name + ".safetensors")
        log = folder / (name + ".json")
        parent = start(job, records)
        if not log.exists():
            if current != variant:
                x = {k: inputs(a, variant, k, v.hidden)[1] for k, v in states.items()}
                current = variant
            role = "train" if step == "sft" else "play"
            net = (
                restored(a.out, parent, cfg) if parent else model.Network(cfg, variant, job["seed"])
            )
            curve = list(model.train(net, x[role], feedback[role], cfg, job["seed"], step))
            result = dict(
                **job,
                curve=curve,
                initial=parent["sha256"] if parent else None,
                parameters=sum(v.numel() for v in net.parameters()),
            )
            validate(cfg, result, job, parent)
            encode.save(net.state_dict(), path)
            saved = dict(**result, sha256=digest(path))
            restored_net = restored(a.out, saved, cfg)
            if any(
                not torch.equal(t, restored_net.state_dict()[k])
                for k, t in net.state_dict().items()
            ):
                raise ValueError("Save and recovery changed trained parameters")
            panel.source.write_once(log, saved)
        record = panel.read(log)
        validate(cfg, record, job, parent)
        records[name] = record
        print(name, record["curve"][-1]["train_delivery"], record["sha256"], flush=True)
    doc = summary(meta, records)
    panel.source.write_once(receipt(a), doc)
    print(len(verify(a)), "fits", doc["updates"], "updates", doc["duels"], "duels", flush=True)


def options(p):
    fit.options(p)
    p.set_defaults(out=ROOT)
    p.add_argument("stage", choices=fit.STAGES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(args.out.resolve().is_relative_to(v.resolve()) for v in (args.cache, args.reports)):
        p.error("Store training files separately")
    fit.prepare()
    if args.verify:
        print(len(verify(args)), "fits checked")
    else:
        train(args)
