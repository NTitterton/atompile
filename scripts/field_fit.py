"""Train a force-aware policy with the same optimizer and feedback as the coordinate controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import coordinate_fit as base
import field_positions as positions
import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import field_policy as model

source = positions.source
panel = base.panel
ROOT = Path("runs/field-policy")


def settings():
    spec = source.recipe()
    if (
        spec["coordinates"] != digest(base.checks.CONFIG)
        or spec["full_turns"] != digest(base.store.menu.CONFIG)
        or tuple(spec["stages"]) != base.fit.STAGES
    ):
        raise ValueError("Changed fitting experiment")
    original = base.checks.settings()
    variants = {k: dict(**v, physical=True) for k, v in spec["variants"].items()}
    return dict(original, variants=variants)


def receipt(a):
    return a.reports / f"field-{a.stage}-fits.json"


def plan(a, version=None):
    raw = base.metadata(a, version)
    pin = a.reports / positions.NAME
    audit = panel.read(pin)
    if (
        audit["config"] != source.PIN
        or audit["script"] != digest(Path(positions.__file__))
        or audit["inputs"] != raw["inputs"]
        or audit["fields"] != digest(a.reports / source.REPORT.name)
        or audit["states"] != digest(a.reports / "full-states.json")
        or audit["placements"] != 820800
    ):
        raise ValueError("Confirm the contact inputs first")
    return dict(
        **raw,
        contact=source.PIN,
        mapping=digest(pin),
        table=digest(source.DEST),
        projection={
            Path(p).name: digest(Path(p))
            for p in (__file__, model.__file__, base.__file__, source.__file__, source.cf.__file__)
        },
    )


def inputs(a, role, arm, fields, hidden=None):
    mode = settings()["variants"][arm]
    sources = base.fit.receipts(a, a.stage)["states"][role]
    rows = base.store.load(a.cache, role, "prompts", sources["prompts"]).to_pylist()
    ids = [r["id"] for r in rows]
    if mode["states"] and hidden is None:
        t = base.store.load(a.cache, role, "states", sources["states"])
        hidden = base.game.Inputs.read(t, ids).hidden
    x = model.Batch.read(rows, hidden if mode["states"] else None, mode, fields)
    return rows, x


def restore(a, row, cfg):
    path = a.out / row["context"] / (row["name"] + ".safetensors")
    if digest(path) != row["sha256"]:
        raise ValueError("Changed field model parameters")
    net = model.Network(cfg, row["variant"], row["seed"])
    t = load_file(path)
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in t.values()):
        raise ValueError("Expected finite float32 model weights")
    net.load_state_dict(t, strict=True)
    if net.state is not None and net.scale.item() <= 0:
        raise ValueError("Missing training scale")
    if row["parameters"] != sum(z.numel() for z in net.parameters()):
        raise ValueError("Wrong model size")
    return net


def verify(a):
    doc = panel.read(receipt(a))
    cfg = settings()
    meta = plan(a, doc["plan"]["torch"])
    models = {}
    tag = fingerprint(meta)
    if panel.read(a.out / tag / "plan.json") != meta:
        raise ValueError("Wrong fitting context")
    for job in base.tasks(cfg, tag):
        row = doc["fits"][job["name"]]
        base.validate(cfg, row, job, base.start(job, models))
        restore(a, row, cfg)
        models[job["name"]] = row
    if doc != base.summary(meta, models):
        raise ValueError("Inconsistent field training")
    return models


def learn(a):
    cfg = settings()
    meta = plan(a)
    fields = source.check(source.DEST, a.reports / source.REPORT.name)
    tag = fingerprint(meta)
    folder = a.out / tag
    panel.source.write_once(folder / "plan.json", meta)
    print(tag, flush=True)
    states, outcomes = base.fit.get(a, a.stage)
    current = None
    finished = {}
    data = {}
    for job in base.tasks(cfg, tag):
        name, arm, step, seed = (job[k] for k in ("name", "variant", "step", "seed"))
        parent = base.start(job, finished)
        log = folder / (name + ".json")
        if not log.exists():
            if current != arm:
                data.clear()
                for role, x in states.items():
                    data[role] = inputs(a, role, arm, fields, x.hidden)[1]
                current = arm
            role = "train" if step == "sft" else "play"
            net = model.Network(cfg, arm, seed) if parent is None else restore(a, parent, cfg)
            curve = list(base.model.train(net, data[role], outcomes[role], cfg, seed, step))
            entry = dict(
                **job,
                curve=curve,
                initial=parent["sha256"] if parent else None,
                parameters=sum(w.numel() for w in net.parameters()),
            )
            base.validate(cfg, entry, job, parent)
            dest = folder / (name + ".safetensors")
            base.encode.save(net.state_dict(), dest)
            entry["sha256"] = digest(dest)
            saved = restore(a, entry, cfg).state_dict()
            if any(not torch.equal(saved[k], v) for k, v in net.state_dict().items()):
                raise ValueError("Failed to recover weights")
            panel.source.write_once(log, entry)
        row = panel.read(log)
        base.validate(cfg, row, job, parent)
        finished[name] = row
        print(name, row["curve"][-1]["train_delivery"], row["sha256"], flush=True)
    doc = base.summary(meta, finished)
    panel.source.write_once(receipt(a), doc)
    print(len(verify(a)), "fits", doc["updates"], "updates", doc["duels"], "duels")


def options(p):
    base.options(p)
    p.set_defaults(out=ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(args.out.resolve().is_relative_to(v.resolve()) for v in (args.cache, args.reports)):
        p.error("Store checkpoints separately")
    base.fit.prepare()
    if args.verify:
        print(len(verify(args)), "fits checked")
    else:
        learn(args)
