"""Fit paired mounting and disturbance policies after the coordinate warm starts."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import coordinate_fit as initial
import torch
import turn_learn as labels
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import encode
from nanollm.posttrain import stress_play as game

CONFIG = initial.checks.CONFIG.with_name("stress-play.json")
PIN = "24e307696fb434edd09dafb3b1c72be9536a16642c109a89cef7d0a1b1136527"
ROOT = Path("runs/stress-play")
panel = initial.panel


def settings(a):
    cfg = panel.read(CONFIG)
    arch = initial.checks.settings()
    if (
        digest(CONFIG) != PIN
        or cfg["coordinate_protocol"] != digest(initial.checks.CONFIG)
        or cfg["states"] != digest(a.reports / "full-states.json")
        or cfg["short"] != digest(a.reports / "full-short.json")
        or tuple(cfg["opponents"]) != game.ARMS
        or tuple(cfg["designers"]) != game.MODES
        or cfg["seeds"] != arch["seeds"]
        or len(set(cfg["tester"]["streams"].values())) != 5
    ):
        raise ValueError("Unexpected training protocol or input records")
    return cfg, arch


def plan(a, version=None):
    return dict(
        protocol=PIN,
        stage=a.stage,
        supervision=digest(initial.receipt(a)),
        torch=version or str(torch.__version__),
        code={
            Path(k).name: digest(Path(k))
            for k in (
                __file__,
                game.__file__,
                initial.__file__,
                labels.__file__,
                initial.model.__file__,
                initial.game.__file__,
                initial.learn.__file__,
                initial.coords.__file__,
                ta.__file__,
                encode.__file__,
            )
        },
    )


def report(a):
    return a.reports / f"stress-{a.stage}-fits.json"


def warm(a, arch, start, mode, seed):
    initial_fit = start[f"{mode}.sft.{seed}"]
    if (
        initial_fit["variant"] != mode
        or initial_fit["step"] != "sft"
        or initial_fit["seed"] != seed
    ):
        raise ValueError("Changed initial model")
    return initial.restored(a.out, initial_fit, arch)


def trials(cfg, start, tag):
    for mode in cfg["designers"]:
        for seed in cfg["seeds"]:
            for arm in cfg["opponents"]:
                yield dict(
                    name=f"{mode}.{arm}.{seed}",
                    mode=mode,
                    seed=seed,
                    arm=arm,
                    parent=start[f"{mode}.sft.{seed}"]["sha256"],
                    context=tag,
                )


def validate(a, cfg, job, row):
    if set(row) != set(job) | {"epochs", "designer", "tester"} or any(
        row[k] != v for k, v in job.items()
    ):
        raise ValueError("Wrong comparison or supervised start")
    spec = cfg["designer"]
    if len(row["epochs"]) != spec["epochs"]:
        raise ValueError("Incomplete training")
    n = ta.SIZES["play"]
    learned = job["arm"] in ("conditional", "global")
    for i, e in enumerate(row["epochs"], 1):
        if (
            e["epoch"] != i
            or e["updates"] * spec["batch"] != n
            or e["proposals"] != n * spec["proposals"]
            or e["tester_updates"] != e["updates"] * int(learned)
            or len(e["conditions"]) != cfg["stages"][a.stage]
            or any(type(k) is not int or k < 0 for k in e["conditions"])
            or sum(e["conditions"]) != e["proposals"]
            or not all(math.isfinite(v) for k, v in e.items() if k != "conditions")
            or not 0 <= e["ordinary"] <= 1.010001
            or not 0 <= e["challenged"] <= 1.010001
            or (job["arm"] == "oracle" and e["challenged"] > e["ordinary"] + 1e-12)
        ):
            raise ValueError("Unmatched updates or incorrect trial counts")


def restore(a, cfg, arch, row):
    folder = a.runs / row["context"]
    models = {
        "designer": initial.model.Network(arch, row["mode"], row["seed"]),
        "tester": game.Tester(cfg["tester"], row["arm"], cfg["stages"][a.stage], row["seed"]),
    }
    for key, net in models.items():
        path = folder / f"{row['name']}.{key}.safetensors"
        if digest(path) != row[key]:
            raise ValueError("Changed " + key + " weights")
        weights = load_file(path)
        if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in weights.values()):
            raise ValueError("Invalid learned weights")
        net.load_state_dict(weights, strict=True)
        net.eval()
    return models["designer"], models["tester"]


def run(a, verify):
    cfg, arch = settings(a)
    start = initial.verify(a)
    original = panel.read(report(a)) if verify else {}
    meta = plan(a, original["plan"]["torch"] if verify else None)
    tag = fingerprint(meta)
    root = a.runs / tag
    if verify:
        if panel.read(root / "plan.json") != meta:
            raise ValueError("Different experiment plan")
    else:
        panel.source.write_once(root / "plan.json", meta)
    print(tag, flush=True)
    fits = {}
    mode = inputs = outcomes = None
    for job in trials(cfg, start, tag):
        name = job["name"]
        entry = root / (name + ".json")
        if not entry.exists() and not verify:
            if outcomes is None:
                x, y = labels.get(a, a.stage)
                hidden = x["play"].hidden
                outcomes = y["play"]
                del x, y
            if mode != job["mode"]:
                mode = job["mode"]
                _, inputs = initial.inputs(a, mode, "play", hidden)
            seed = job["seed"]
            net = warm(a, arch, start, mode, seed)
            opponent = game.Tester(cfg["tester"], job["arm"], cfg["stages"][a.stage], seed)
            epochs = list(game.train(net, inputs, outcomes, cfg, seed, opponent))
            item = dict(**job, epochs=epochs)
            for key, model in (("designer", net), ("tester", opponent)):
                path = root / f"{name}.{key}.safetensors"
                encode.save(model.state_dict(), path)
                item[key] = digest(path)
            validate(a, cfg, job, item)
            panel.source.write_once(entry, item)
        record = panel.read(entry)
        validate(a, cfg, job, record)
        restore(a, cfg, arch, record)
        fits[name] = record
        if not verify:
            last = record["epochs"][-1]
            print(name, last["ordinary"], last["challenged"], flush=True)
    epochs = [r for v in fits.values() for r in v["epochs"]]
    data = dict(
        plan=meta,
        context=tag,
        fits=fits,
        proposals=sum(r["proposals"] for r in epochs),
        updates=sum(r["updates"] for r in epochs),
        tester_updates=sum(r["tester_updates"] for r in epochs),
    )
    if verify:
        if original != data:
            raise ValueError("Different fitting results")
    else:
        panel.source.write_once(report(a), data)
    print(
        len(fits),
        "fits",
        data["proposals"],
        "proposals",
        data["updates"],
        "designer and",
        data["tester_updates"],
        "opponent updates",
        flush=True,
    )
    return fits


def options(p):
    initial.options(p)
    p.add_argument("--runs", type=Path, default=ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(
        args.runs.resolve().is_relative_to(b.resolve())
        for b in (args.reports, args.out, args.cache)
    ):
        p.error("Store new weights separately")
    labels.prepare()
    run(args, args.verify)
