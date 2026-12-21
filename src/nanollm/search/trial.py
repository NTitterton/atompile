"""Validation-only checkpoint selection for a five-query design editor."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest
from nanollm.posttrain.encode import save
from nanollm.posttrain.trial import code_digest

from .learn import copy_policy, epoch, evaluate
from .model import Editor
from .table import Pool, separate


def signature():
    h = hashlib.sha256(code_digest().encode())
    package = Path(__file__).parent
    for name in (
        "trial",
        "model",
        "features",
        "table",
        "env",
        "learn",
        "../posttrain/moving_arena",
        "../gears/kinetic",
    ):
        h.update((package / (name + ".py")).read_bytes())
    return h.hexdigest()


def restore(folder, *, verify=True):
    record = json.loads((folder / "locked.json").read_bytes())
    recipe = json.loads((folder / "recipe.json").read_bytes())
    if (
        digest(folder / "recipe.json") != record["recipe"]
        or verify
        and recipe["code"] != signature()
        or digest(folder / "model.safetensors") != record["sha256"]
    ):
        raise ValueError("The editor checkpoint or search implementation changed")
    model = Editor(recipe["settings"])
    model.load_state_dict(load_file(folder / "model.safetensors"))
    return model.requires_grad_(False).eval()


def select(folder, settings, model, phase, pool, valid):
    cfg = settings[phase]
    path = folder / (phase + ".safetensors")
    log = folder / (phase + ".json")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=0.01)
    league = [copy_policy(model)] if phase == "rl" else None
    best = None
    curve = []
    for index in range(cfg["epochs"] + 1):
        if index == 0:
            training = {"duels": 0, "seconds": 0.0}
        else:
            for g in opt.param_groups:
                g["lr"] = cfg["learning_rate"] * (
                    0.25 + 0.75 * math.cos((index - 1) * math.pi / 2 / cfg["epochs"]) ** 2
                )
            training = epoch(model, pool, opt, cfg, league)
            if league is not None:
                league.append(copy_policy(model))
        validation, _ = evaluate(model, valid)
        item = dict(epoch=index, validation=validation, training=training)
        curve.append(item)
        print(
            phase,
            index,
            round(validation["area"], 6),
            "utility after 1,5",
            round(validation["best"][0], 5),
            round(validation["best"][-1], 5),
            "seconds",
            training["seconds"],
            flush=True,
        )
        if (index > 0 or phase == "rl") and (
            best is None or validation["area"] > best["validation"]["area"]
        ):
            save(model.state_dict(), path)
            best = item
        atomic_json(log, curve)
    model.load_state_dict(load_file(path))
    selected, moves = evaluate(model, valid)
    if abs(selected["area"] - best["validation"]["area"]) > 1e-6:
        raise ValueError("Restoring the selected model changed its score")
    report = dict(
        epoch=best["epoch"],
        validation=selected,
        sha256=digest(path),
        duels=sum(r["training"]["duels"] for r in curve),
        training_seconds=sum(r["training"]["seconds"] for r in curve),
        curve_sha256=digest(log),
    )
    save(dict(moves=moves), folder / (phase + "-validation.safetensors"))
    return report


def train(config, root, output):
    settings = json.loads(config.read_bytes())
    if settings["version"] != "edits-v1":
        raise ValueError("Unsupported editor recipe")
    if (output / "locked.json").exists():
        raise ValueError("Editor selection already locked")
    torch.manual_seed(settings["seed"])
    train, play, valid = [
        Pool.load(r, settings["mix"], root) for r in ("train", "play", "validation")
    ]
    separate(train, play, valid)
    recipe = dict(
        settings=settings,
        code=signature(),
        torch=str(torch.__version__),
        prompt_files=dict(train=train.inputs, play=play.inputs, validation=valid.inputs),
    )
    record = output / "recipe.json"
    if record.exists() and json.loads(record.read_bytes()) != recipe:
        raise ValueError("Changed run recipe")
    atomic_json(record, recipe)
    model = Editor(settings)
    supervised = select(output, settings, model, "sft", train, valid)
    reinforced = select(output, settings, model, "rl", play, valid)
    blind, _ = evaluate(model, valid, feedback=False)
    # This control keeps the same openings as the editor but never consults
    # earlier utility measurements to choose an edit.
    save(model.state_dict(), output / "model.safetensors")
    summary = dict(
        recipe=digest(record),
        sha256=digest(output / "model.safetensors"),
        parameters=sum(p.numel() for p in model.parameters()),
        sft=supervised,
        rl=reinforced,
        without_feedback=blind,
        train=len(train),
        play=len(play),
        validation=len(valid),
        cloud_usd=0,
    )
    atomic_json(output / "locked.json", summary)
    loaded = restore(output)
    metrics, _ = evaluate(loaded, valid)
    if abs(metrics["area"] - reinforced["validation"]["area"]) > 1e-6:
        raise ValueError("Changed score on final load")
    print("Locked", summary["sha256"], flush=True)
    return summary
