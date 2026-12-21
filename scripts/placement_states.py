"""Recover GPT-OSS-120B final prompt states and the frozen vocabulary partition on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.machines import PLACEMENTS
from atompile.snapshot import Snapshot
from nanollm.posttrain.adapter import Readout
from nanollm.posttrain.backbone import checkpoint, metadata
from nanollm.posttrain.boundaries import Dataset
from nanollm.posttrain.encode import save

NAME = "gpt-oss"
MODEL_HEAD = "model-00012-of-00014.safetensors"
FOLDER = Path("runs/features") / NAME
CACHE = Path("runs/boundaries")
STATES = Path("runs/placement-states")
ROBUST = Path("configs/robust.json")
VALIDATION = ("train", "play", "validation")


def features(data, task, role):
    key = f"data/design/{role}/{task}.parquet"
    src = referenced(data.root, data.files, key)
    if data.files[key]["split"] != role or task not in PLACEMENTS:
        raise ValueError("Unknown prompt group")
    return Dataset.read(CACHE, NAME, 4, 8192, src, "train" if role == "play" else role)


def restore(dataset, head):
    output = torch.empty((len(dataset.rows), head.base.shape[1]), dtype=head.base.dtype)
    used = torch.zeros(len(output), dtype=torch.bool)
    for batch in dataset.batches:
        f = batch.read("cpu")
        state = f["reference"]
        if (
            state.dtype != output.dtype
            or state.shape != (len(batch.indexes), output.shape[1])
            or used[batch.indexes].any()
        ):
            raise ValueError("Changed final state or duplicate prompt")
        output[batch.indexes] = state
        used[batch.indexes] = True
        del f, state
    if not bool(used.all()) or not torch.isfinite(output).all():
        raise ValueError("Incomplete or invalid prompt states")
    return output


def read_weight(head):
    spec = metadata(NAME)["files"][MODEL_HEAD]
    path = checkpoint(NAME) / MODEL_HEAD
    if "sha256:" + digest(path) != spec["checksum"]:
        raise ValueError("Changed GPT-OSS output shard")
    with safe_open(path, framework="pt", device="cpu") as f:
        weight = f.get_tensor("lm_head.weight")
    if (
        tuple(weight.shape) != (head.vocab, head.base.shape[1])
        or weight.dtype != head.base.dtype
        or not torch.equal(weight[head.tokens], head.base)
        or head.softcap
    ):
        raise ValueError("Cached output projection disagrees with the checkpoint")
    return weight


@torch.no_grad()
def partition(h, weight, tokens, *, tile=4096, batch=1024):
    """Stream the unmodified vocabulary. Match the BF16 projection and FP32 logsumexp."""
    if (
        min(tile, batch) < 1
        or h.ndim != 2
        or weight.ndim != 2
        or h.shape[1] != weight.shape[1]
        or h.dtype != weight.dtype
        or not 0 < len(tokens) < len(weight)
        or tokens.unique().numel() != len(tokens)
        or int(tokens.min()) < 0
        or int(tokens.max()) >= len(weight)
    ):
        raise ValueError("Invalid head or partition size")
    maximum = torch.full((len(h),), -torch.inf, dtype=torch.float32)
    z = maximum.clone()
    for first in range(0, len(weight), tile):
        layer = weight[first : first + tile].float()
        blocked = tokens[(tokens >= first) & (tokens < first + len(layer))] - first
        for i in range(0, len(h), batch):
            ix = slice(i, i + batch)
            raw = (h[ix].float() @ layer.T).to(weight.dtype).float()
            raw[:, blocked] = -torch.inf
            maximum[ix] = torch.maximum(maximum[ix], raw.amax(dim=1))
            z[ix] = torch.logaddexp(z[ix], raw.logsumexp(dim=1))
    if not torch.isfinite(z).all() or not torch.isfinite(maximum).all() or (z < maximum).any():
        raise ValueError("Bad normalization constant")
    return z, maximum


def location(root, role, task):
    if task not in PLACEMENTS or role not in (*VALIDATION, "test"):
        raise ValueError("Unknown placement source")
    return root / role / (task + ".safetensors")


def recipe(source, task, role, pin):
    return dict(
        model=NAME,
        revision=metadata(NAME)["revision"],
        role=role,
        task=task,
        source=pin,
        input_sha256=source.signature["recipe"]["input_sha256"],
        features=source.signature["manifest_sha256"],
        script=digest(Path(__file__)),
        output=digest(FOLDER / "readout.safetensors"),
        projection=metadata(NAME)["files"][MODEL_HEAD]["checksum"],
        rows=len(source.rows),
        tokens=source.signature["tokens"],
    )


def recover(source, task, role, root, pin):
    path = location(root, role, task)
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if meta["recipe"] != recipe(source, task, role, pin) or digest(path) != meta["sha256"]:
        raise ValueError("Incompatible state export")
    t = load_file(path)
    n = len(source.rows)
    if (
        set(t) != {"hidden", "other", "max_other"}
        or t["hidden"].shape != (n, 2880)
        or t["hidden"].dtype != torch.bfloat16
        or t["other"].shape != (n,)
        or t["max_other"].shape != (n,)
        or not all(torch.isfinite(x).all() for x in t.values())
        or (t["max_other"] > t["other"]).any()
    ):
        raise ValueError("Corrupt prompt-state file")
    return t, meta


def run(a):
    data = Snapshot(a.machines, sha256=json.loads(ROBUST.read_bytes())["machines"])
    if a.test:
        record = json.loads(a.selection.read_bytes())
        if (
            record.get("phase") != "selected"
            or record.get("machines") != data.sha256
            or not record.get("runs")
        ):
            raise ValueError("Lock all choices before preparing the test inputs")
    readout = Readout.load(FOLDER)
    weight = None
    for role in ("test",) if a.test else VALIDATION:
        for task in PLACEMENTS:
            dataset = features(data, task, role)
            path = location(a.out, role, task)
            note = path.with_suffix(".json")
            if not note.exists():
                if weight is None:
                    weight = read_weight(readout)
                path.parent.mkdir(parents=True, exist_ok=True)
                h = restore(dataset, readout)
                print(role, task, "verified", len(h), "states", flush=True)
                z, maximum = partition(h, weight, readout.tokens)
                save(dict(hidden=h, other=z, max_other=maximum), path)
                atomic_json(
                    note, dict(recipe=recipe(dataset, task, role, data.sha256), sha256=digest(path))
                )
                del h, z, maximum
            _, meta = recover(dataset, task, role, a.out, data.sha256)
            print(role, task, "ready", meta["sha256"][:12], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("machines", type=Path)
    p.add_argument("--out", type=Path, default=STATES)
    p.add_argument("--test", action="store_true")
    p.add_argument("--selection", type=Path, default=Path("runs/placement-study/selection.json"))
    p.add_argument("--threads", type=int, choices=range(1, 5), default=2)
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.machines.resolve()):
        p.error("Store states outside the source dataset")
    torch.set_num_threads(args.threads)
    run(args)
