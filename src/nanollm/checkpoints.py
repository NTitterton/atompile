"""Read-only checks on final training states independent of Torch, CUDA and the model."""

from __future__ import annotations

import json
import math
import re

import numpy as np
from safetensors.numpy import load_file

from atompile.fetch import digest


def factors(restart, inference, updates, scale):
    """Recreate the deployed representation from all raw factors at the same epoch."""
    layer = re.compile(r"model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj\.[AB])")
    indices = sorted({int(m[1]) for name in inference if (m := layer.fullmatch(name))})
    if (
        not indices
        or indices != list(range(indices[0], indices[-1] + 1))
        or updates < 1
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Unexpected checkpoint layers, step or feature scale")
    mapping = {f"action.{k}": f"lm_head.{k}" for k in "AB"}
    for j, index in enumerate(indices):
        for kind in "qkvo":
            for side in "AB":
                suffix = f"self_attn.{kind}_proj.{side}"
                mapping["layers." + str(j) + "." + suffix] = (
                    "model.layers." + str(index) + "." + suffix
                )
    keys = set()
    count = 0
    for name, target in mapping.items():
        raw = "weight/" + name
        params = f"opt/{name}/"
        keys.update([raw, params + "step", params + "exp_avg", params + "exp_avg_sq"])
        weight = restart[raw]
        deployed = inference[target]
        if (
            weight.ndim != 2
            or weight.dtype != np.float32
            or not np.isfinite(weight).all()
            or deployed.dtype != weight.dtype
        ):
            raise ValueError("Invalid factor representation")
        count += weight.size
        expected = weight * np.float32(scale) if name == "action.A" else weight
        if deployed.shape != expected.shape or expected.tobytes() != deployed.tobytes():
            raise ValueError(f"Changed factor {name}")
        step = restart[params + "step"]
        m = restart[params + "exp_avg"]
        v = restart[params + "exp_avg_sq"]
        if (
            step.shape != ()
            or float(step) != updates
            or any(
                x.shape != weight.shape or x.dtype != weight.dtype or not np.isfinite(x).all()
                for x in (m, v)
            )
            or np.any(v < 0)
        ):
            raise ValueError(f"Invalid Adam buffer for {name}")
    if keys != restart.keys() or set(mapping.values()) != inference.keys():
        raise ValueError("Unexpected checkpoint tensors")
    return dict(
        parameters=count, factors=len(mapping), optimizer_tensors=3 * len(mapping), updates=updates
    )


def check(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    report = read("result.json")
    doc = read("latest.json")
    recipe = read("recipe.json")
    epochs = report["epochs"]
    steps = report["updates"]
    slot = doc["slot"]
    raw = folder / f"state-{slot}.safetensors"
    curve = folder / "curve.json"
    if (
        report["model"] != "gpt-oss"
        or report["phase"] != recipe["phase"]
        or not (digest(folder / "recipe.json") == report["recipe"] == doc["recipe"])
        or doc["updates"]
        or slot not in (0, 1)
        or digest(raw) != doc["sha256"]
        or digest(curve) != report["history_sha256"]
        or read("curve.json") != doc["history"]
        or [h["epoch"] for h in doc["history"]] != list(range(epochs + 1))
        or epochs != recipe["settings"][recipe["phase"]]["epochs"]
        or sum(r["training"]["updates"] for r in doc["history"][1:]) != steps
        or len(doc["league"]) != (epochs if report["phase"] == "rl" else 0)
    ):
        raise ValueError("Incomplete training stage or changed history")
    for j, value in enumerate(doc["league"]):
        if digest(folder / f"policy-{j}.safetensors") != value:
            raise ValueError("Changed league history")
    for row in doc["history"]:
        path = folder / f"epoch-{row['epoch']}.safetensors"
        if digest(path) != row["sha256"]:
            raise ValueError("Changed adapter history")
    if (
        report["best"] not in doc["history"]
        or digest(folder / "best.safetensors") != report["best"]["sha256"]
    ):
        raise ValueError("Changed recommendation")
    if "train" in recipe:
        inputs = recipe["train"]
    else:
        inputs = recipe["inputs"].get("train") or recipe["inputs"]["supervision"]
    n = sum(x["rows"] for x in inputs)
    # Report the multiplier actually used on the float32 adapter. Python 3.11 and
    # 3.12 can differ in the last bit of a double-precision sum of the same shards.
    mean_square = math.fsum(x["rows"] / x["scale"] ** 2 for x in inputs) / n
    scale = float(np.float32(mean_square**-0.5))
    summary = factors(load_file(raw), load_file(path), steps, scale)
    if report["parameters"] != summary["parameters"]:
        raise ValueError("Different number of parameters")
    return dict(
        **summary,
        phase=report["phase"],
        origin=recipe["origin"],
        initial=doc["history"][0]["sha256"],
        best_epoch=report["best"]["epoch"],
        opponents=len(doc["league"]),
        scale=scale,
        epoch=epochs,
        history=report["history_sha256"],
        restart=doc["sha256"],
        final=doc["history"][-1]["sha256"],
        best=report["best"]["sha256"],
    )


def stages(folder):
    """Self-play must start from the exact supervised selection, even if it was early."""
    sft = check(folder / "sft")
    rl = check(folder / "rl")
    if (
        sft["phase"] != "sft"
        or rl["phase"] != "rl"
        or not sft["best"] == rl["origin"] == rl["initial"]
    ):
        raise ValueError("League did not start with the selected supervised weights")
    return dict(sft=sft, rl=rl)
