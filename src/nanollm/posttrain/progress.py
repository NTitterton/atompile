"""Crash-safe, tensor-only restart points for one constant training recipe."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import atomic_json, digest

from .encode import save


def initialize(run: Path, recipe):
    path = run / "recipe.json"
    if path.exists():
        if json.loads(path.read_bytes()) != recipe:
            raise ValueError("Training run, input cache or code changed. Use a new destination")
    else:
        atomic_json(path, recipe)
    return digest(path)


def trainable(module):
    return {k: p for k, p in module.named_parameters() if p.requires_grad}


def checkpoint(engine, folder, manifest, history, updates, league):
    """Alternate slots so an interrupted write leaves the previous save readable."""
    path = folder / "latest.json"
    slot = 1 - json.loads(path.read_bytes())["slot"] if path.exists() else 0
    tensor_path = folder / f"state-{slot}.safetensors"
    params = trainable(engine.decoder)
    content = {}
    for name, p in params.items():
        content["weight/" + name] = p.detach()
        state = engine.optimizer.state[p]
        for k, v in state.items():
            if not isinstance(v, torch.Tensor):
                raise ValueError("Only tensor-valued optimizer states are supported")
            content[f"opt/{name}/{k}"] = v
    save(content, tensor_path)
    atomic_json(
        path,
        dict(
            recipe=manifest,
            slot=slot,
            sha256=digest(tensor_path),
            history=history,
            updates=updates,
            league=league,
        ),
    )


@torch.no_grad()
def resume(engine, folder, manifest):
    path = folder / "latest.json"
    doc = json.loads(path.read_bytes())
    slot = doc["slot"]
    src = folder / f"state-{slot}.safetensors"
    if slot not in (0, 1) or doc["recipe"] != manifest or digest(src) != doc["sha256"]:
        raise ValueError("Restart checkpoint changed")
    data = load_file(src)
    history, updates = doc["history"], doc["updates"]
    n = len(history) - 1
    if (
        not 0 <= n <= len(engine.steps)
        or [e["epoch"] for e in history] != list(range(n + 1))
        or (updates and (n >= len(engine.steps) or len(updates) > len(engine.steps[n])))
    ):
        raise ValueError("Invalid training position")
    for record in history:
        check = folder / f"epoch-{record['epoch']}.safetensors"
        if digest(check) != record["sha256"]:
            raise ValueError("Historical adapter changed")
    for name, p in trainable(engine.decoder).items():
        weight = data.pop("weight/" + name)
        if p.shape != weight.shape or p.dtype != weight.dtype or not torch.isfinite(weight).all():
            raise ValueError("Corrupt trainable tensor")
        p.copy_(weight)
        if n or updates:
            state = engine.optimizer.state[p]
            for key in ("step", "exp_avg", "exp_avg_sq"):
                value = data.pop(f"opt/{name}/{key}")
                if not torch.isfinite(value).all() or (
                    value.numel() != 1 if key == "step" else value.shape != p.shape
                ):
                    raise ValueError("Corrupt Adam buffer")
                state[key] = value if key == "step" else value.to(p.device)
    if data:
        raise ValueError("Unexpected restart tensors")
    league = doc["league"]
    if (engine.phase != "rl" and league) or (
        engine.phase == "rl" and len(league) != n + int(bool(updates))
    ):
        raise ValueError("Inconsistent opponent history")
    for i, checksum in enumerate(league):
        p = folder / f"policy-{i}.safetensors"
        if digest(p) != checksum:
            raise ValueError("Changed opponent")
        policy = load_file(p)["logp"]
        if policy.shape != engine.play.allowed.shape or not torch.isfinite(policy).all():
            raise ValueError("Bad opponent snapshot")
        engine.league.append(policy.to(engine.play.device))
    return history, updates, league


def opponent(engine, folder):
    if engine.phase != "rl":
        raise ValueError("Cannot save an opponent for supervised training")
    index = len(engine.league)
    path = folder / f"policy-{index}.safetensors"
    policy = engine.play.snapshot(engine.decoder, engine.cfg["temperature"])
    if not torch.isfinite(policy).all():
        raise ValueError("Invalid self-play policy")
    save({"logp": policy}, path)
    engine.league.append(policy)
    return digest(path)
