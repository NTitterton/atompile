"""Fit and checkpoint only the supervised and self-play roles of Full Turns."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pyarrow as pa
import torch
import turn_store as store
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import adapter, encode, learn
from nanollm.posttrain import turn_policy as tp

panel = store.menu.panel
REPORTS = store.menu.REPORTS
OUT = Path("runs/full-policy")
STAGES = ("short", "full")
NAMES = {
    "short": ("short.sft", "short.league"),
    "full": ("short.transfer", "full.sft", "full.league", "full.direct"),
}
FITS = {"short": "full-fits-short.json", "full": "full-fits.json"}


def prepare():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pa.set_cpu_count(1)


def receipts(a, stage):
    meta = {}
    for name in ["states", "short"] + (["train"] if stage == "full" else []):
        path = a.reports / f"full-{name}.json"
        doc = panel.read(path)
        if doc["protocol"] != digest(store.POLICY):
            raise ValueError("Wrong training configuration")
        if name != "train" and digest(path) != digest(a.cache / (name + ".json")):
            raise ValueError("Changed input reports")
        meta[name] = doc["roles"]
    return meta


def plan(a, stage, *, torch_version=None):
    return dict(
        version=torch_version if torch_version else str(torch.__version__),
        source={
            Path(f).name: digest(Path(f))
            for f in (
                __file__,
                store.__file__,
                ta.__file__,
                tp.__file__,
                adapter.__file__,
                encode.__file__,
                learn.__file__,
            )
        },
        protocol=digest(store.POLICY),
        stage=stage,
        states=digest(a.reports / "full-states.json"),
        short=digest(a.reports / "full-short.json"),
        cycles=digest(a.reports / "full-train.json") if stage == "full" else None,
        parent=digest(a.reports / FITS["short"]) if stage == "full" else None,
        roles=["train", "play"],
    )


def get(a, stage):
    proof = receipts(a, stage)
    states = {}
    rewards = {}
    seen = set()
    for role in ("train", "play"):
        entry = proof["states"][role]
        ids = store.load(a.cache, role, "prompts", entry["prompts"])["id"].to_pylist()
        if seen.intersection(ids):
            raise ValueError("Used a supervised request for play")
        seen.update(ids)
        states[role] = tp.Inputs.read(store.load(a.cache, role, "states", entry["states"]), ids)
        name = "cycles" if stage == "full" else "short"
        row = proof["train" if stage == "full" else "short"][role]
        t = store.load(a.cache, role, name, row[name])
        values = ta.unpack(name, t, ids)
        if values["passed"].sum() != row["passes"] or values["delivery"].size != row["grades"]:
            raise ValueError("Wrong training grades")
        rewards[role] = tp.Outcomes(values["delivery"])
    return states, rewards


def order(cfg, stage):
    for seed in cfg["seeds"]:
        for arm in NAMES[stage]:
            yield f"{arm}.{seed}", arm, seed


def validate(row, cfg, name, arm, seed, context, previous):
    rl = cfg["runs"].get(arm)
    start = None if not rl else previous[f"{rl['sft']}.sft.{seed}"]["sha256"]
    n = ta.SIZES["play" if rl else "train"]
    epochs = cfg["rl" if rl else "sft"]["epochs"]
    if (
        row["name"] != name
        or row["seed"] != seed
        or row["context"] != context
        or row["initial"] != start
        or row["arm"] != arm
        or not 0 < row["scale"] < 1e6
        or row["parameters"] != (ta.N + ta.WIDTH) * cfg["rank"]
        or len(row["curve"]) != epochs
    ):
        raise ValueError("Wrong fit or initial checkpoint")
    for i, q in enumerate(row["curve"], 1):
        if (
            q["epoch"] != i
            or q["updates"] * cfg["batch"] != n
            or not all(math.isfinite(v) for v in q.values())
            or not 0 <= q["legal_top"] <= n
            or not 1 <= q["actions"] <= ta.N
            or not 0 <= q["train_delivery"] <= 1.01000001
        ):
            raise ValueError("Unexpected epoch")
        if rl:
            samples = n * cfg["rl"]["group"]
            if (
                q["samples"] != samples
                or q["duels"] != samples * rl["duel"]
                or not 0 <= q["current_prompts"] <= n * rl["duel"]
            ):
                raise ValueError("Mismatched policy-gradient training budget")


def restore(root, row, cfg):
    path = root / row["context"] / (row["name"] + ".safetensors")
    if digest(path) != row["sha256"]:
        raise ValueError("Changed saved weights")
    network = tp.initialize(cfg, row["seed"], row["scale"])
    data = load_file(path)
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in data.values()):
        raise ValueError("Invalid trained weights")
    network.load_state_dict(data, strict=True)
    return network


def summarize(plan, records):
    epochs = [e for r in records.values() for e in r["curve"]]
    return dict(
        plan=plan,
        context=fingerprint(plan),
        fits=records,
        updates=sum(e["updates"] for e in epochs),
        duels=sum(e.get("duels", 0) for e in epochs),
        samples=sum(e.get("samples", 0) for e in epochs),
    )


def verify(a, stage):
    cfg = store.settings()
    doc = panel.read(a.reports / FITS[stage])
    version = doc["plan"]["version"]
    meta = plan(a, stage, torch_version=version)
    records = {} if stage == "short" else verify(a, "short")
    for name, arm, seed in order(cfg, stage):
        row = doc["fits"][name]
        validate(row, cfg, name, arm, seed, fingerprint(meta), records)
        restore(a.out, row, cfg)
        records[name] = row
    if doc != summarize(meta, records) or len({v["scale"] for v in records.values()}) != 1:
        raise ValueError("Incomplete or incompatible fitting record")
    return records


def train(a):
    cfg = store.settings()
    if a.verify:
        print(len(verify(a, a.stage)), "verified fits")
        return
    records = {} if a.stage == "short" else verify(a, "short")
    states, rewards = get(a, a.stage)
    scale = states["train"].scale()
    meta = plan(a, a.stage)
    tag = fingerprint(meta)
    folder = a.out / tag
    panel.source.write_once(folder / "plan.json", meta)
    print(tag, "scale", scale, flush=True)
    for name, arm, seed in order(cfg, a.stage):
        parent = cfg["runs"].get(arm)
        path = folder / (name + ".safetensors")
        log = folder / (name + ".json")
        if not log.exists():
            if parent:
                ref = records[f"{parent['sft']}.sft.{seed}"]
                network = restore(a.out, ref, cfg)
                if network.scale != scale or parent["reward"] != a.stage:
                    raise ValueError("Incompatible continuation")
                start = ref["sha256"]
                it = tp.play(
                    network, states["play"], rewards["play"], cfg, seed, duel=parent["duel"]
                )
            else:
                network = tp.initialize(cfg, seed, scale)
                start = None
                it = tp.supervise(network, states["train"], rewards["train"], cfg, seed)
            result = dict(
                context=tag,
                name=name,
                arm=arm,
                seed=seed,
                initial=start,
                parameters=sum(p.numel() for p in network.parameters()),
                scale=scale,
                curve=list(it),
            )
            validate(result, cfg, name, arm, seed, tag, records)
            # Keep A and the scale separate here. Apply the scale once for the PEFT export.
            encode.save(network.state_dict(), path)
            result.update(sha256=digest(path))
            check = restore(a.out, result, cfg)
            if any(
                not torch.equal(v, check.state_dict()[k]) for k, v in network.state_dict().items()
            ):
                raise ValueError("Inexact checkpoint")
            panel.source.write_once(log, result)
        row = panel.read(log)
        validate(row, cfg, name, arm, seed, tag, records)
        records[name] = row
        print(name, row["curve"][-1]["train_delivery"], row["sha256"], flush=True)
    doc = summarize(meta, records)
    panel.source.write_once(a.reports / FITS[a.stage], doc)
    print(len(verify(a, a.stage)), "fits", doc["duels"], "duels", doc["updates"], "updates")


def options(p):
    p.add_argument("--cache", type=Path, default=store.CACHE)
    p.add_argument("--reports", type=Path, default=REPORTS)
    p.add_argument("--out", type=Path, default=OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--verify", action="store_true")
    options(p)
    args = p.parse_args()
    if any(args.out.resolve().is_relative_to(v.resolve()) for v in (args.cache, args.reports)):
        p.error("Store learned weights separately")
    prepare()
    train(args)
