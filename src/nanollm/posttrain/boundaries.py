"""Batch-aligned training cache for the last transformer blocks.

Each file holds the original padded decoder inputs for one microbatch, its
unpadded lengths, and one reference state per row to check exact reconstruction.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import shutil
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from atompile.curriculum import examples
from atompile.fetch import GB, atomic_json, digest

from .adapter import Readout
from .decoder import Decoder, LoRAConfig, boundary, capture, load_head
from .encode import ACTION_ID, save, signature, token_batches
from .text import Encoding

FORMAT = "decoder-v1"


def source_hash():
    chunks = [inspect.getsource(f) for f in (boundary, capture, padded, partitions)]
    return hashlib.sha256("\n".join(chunks).encode()).hexdigest()


def padded(batch, pad, device):
    indexes, seqs = zip(*batch, strict=True)
    width = max(len(x) for x in seqs)
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=device)
    lengths = torch.tensor([len(x) for x in seqs], device=device)
    return list(indexes), ids, lengths


def partitions(codec, data, budget):
    for ex in data:
        if any(x not in ACTION_ID for x in ex.actions):
            raise ValueError("Cannot represent a design or science answer")
    lengths = [(i, codec.prompt(ex.prompt)) for i, ex in enumerate(data)]
    lengths.sort(key=lambda p: len(p[1]))
    yield from token_batches(lengths, budget)


def identity(name, depth, budget, source):
    return dict(
        format=FORMAT,
        backbone=signature(name),
        capture=source_hash(),
        depth=depth,
        budget=budget,
        input_sha256=digest(source),
    )


def folder_for(root, name, depth, budget, source):
    return root / name / f"L{depth}-{budget}" / digest(source)[:20]


def require_space(folder, reserve, size):
    if reserve < 0 or size < 0 or shutil.disk_usage(folder).free < reserve + size:
        raise ValueError("Insufficient free space above decoder cache reserve")


@dataclass
class Prepared:
    path: Path
    indexes: list[int]
    size: int
    tokens: int
    sha256: str
    verified: bool = False

    def read(self, device):
        if self.path.stat().st_size != self.size or (
            not self.verified and digest(self.path) != self.sha256
        ):
            raise ValueError(f"Damaged boundary file {self.path}")
        batch = load_file(self.path)
        if (
            batch.pop("index").tolist() != self.indexes
            or int(batch["lengths"].sum()) != self.tokens
            or batch["hidden"].ndim != 3
            or batch["hidden"].shape[0] != len(self.indexes)
            or not 0 < batch["lengths"].min() <= batch["lengths"].max() <= batch["hidden"].shape[1]
            or tuple(batch["reference"].shape) != (len(self.indexes), batch["hidden"].shape[2])
        ):
            raise ValueError("Unexpected decoder cache layout")
        if not self.verified:
            for x in batch.values():
                if x.is_floating_point() and not torch.isfinite(x).all():
                    raise ValueError("Non-finite boundary state")
        self.verified = True
        return {k: v.to(device) for k, v in batch.items()}


@dataclass
class Dataset:
    rows: list
    batches: list[Prepared]
    signature: dict
    scale: float

    @classmethod
    def read(cls, root, name, depth, budget, source, split):
        folder = folder_for(root, name, depth, budget, source)
        manifest = json.loads((folder / "complete.json").read_bytes())
        if manifest["recipe"] != identity(name, depth, budget, source):
            raise ValueError("Decoder feature source changed")
        rows = list(examples([source]))
        if not rows or any(r.split != split for r in rows) or len(rows) != manifest["rows"]:
            raise ValueError("Wrong split or number of examples")
        items = []
        used = []
        for i, record in enumerate(manifest["batches"]):
            if (
                record["file"] != f"{i:05d}.safetensors"
                or not 0 < record["tokens"] <= budget
                or not record["indexes"]
                or record["bytes"] < 1
            ):
                raise ValueError("Bad cached indexes")
            items.append(
                Prepared(
                    folder / record["file"],
                    record["indexes"],
                    record["bytes"],
                    record["tokens"],
                    record["sha256"],
                )
            )
            used.extend(record["indexes"])
        if (
            sorted(used) != list(range(len(rows)))
            or len({r.id for r in rows}) != len(rows)
            or sum(b.tokens for b in items) != manifest["tokens"]
        ):
            raise ValueError("Incomplete decoder coverage")
        info = {k: v for k, v in manifest.items() if k != "batches"}
        info["manifest_sha256"] = digest(folder / "complete.json")
        return cls(rows, items, info, manifest["scale"])


@torch.no_grad()
def prepare(model, depth, budget, source, root, *, reserve=900 * GB, codec=None):
    folder = folder_for(root, model.name, depth, budget, source)
    if codec is None:
        codec = Encoding(model.name)
    recipe = identity(model.name, depth, budget, source)
    rows = list(examples([source]))
    if not rows or len({r.id for r in rows}) != len(rows):
        raise ValueError("Duplicate or empty prompt source")
    folder.mkdir(parents=True, exist_ok=True)
    plan = folder / "recipe.json"
    if plan.exists() and json.loads(plan.read_bytes()) != recipe:
        raise ValueError("Incompatible boundary capture")
    atomic_json(plan, recipe)
    start = time.monotonic()
    total = new = 0
    seen_gb = 0
    records = []
    for i, batch in enumerate(partitions(codec, rows, budget)):
        path = folder / f"{i:05d}.safetensors"
        proof = path.with_suffix(".json")
        tick = time.monotonic()
        if path.exists() and proof.exists():
            record = json.loads(proof.read_bytes())
            if (
                record["indexes"] != [k for k, _ in batch]
                or record["tokens"] != sum(len(s) for _, s in batch)
                or record["bytes"] != path.stat().st_size
                or record["sha256"] != digest(path)
            ):
                raise ValueError("Changed partial training cache")
        else:
            positions, tokens, lengths = padded(batch, codec.pad, model.projection.weight.device)
            cache = capture(model, depth, tokens, lengths)
            cache["index"] = torch.tensor(positions)
            if not all(
                torch.isfinite(t).all().item() for t in cache.values() if t.is_floating_point()
            ):
                raise ValueError("Nonfinite frozen prefix")
            size = sum(t.numel() * t.element_size() for t in cache.values())
            require_space(folder, reserve, size + 65536)
            save(cache, path)
            record = {
                "file": path.name,
                "indexes": positions,
                "tokens": int(lengths.sum()),
                "padded": tokens.numel(),
                "mean_square": cache["reference"].float().square().mean().item(),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
                "seconds": round(time.monotonic() - tick, 4),
            }
            del cache
            atomic_json(proof, record)
            new += record["tokens"]
        records.append(record)
        total += record["tokens"]
        seen_gb += record["bytes"] / GB
        if i == 0 or (i + 1) % 12 == 0:
            print(
                f"{source} batch {i + 1}. {total:,} tokens, {seen_gb:.2f} GB, "
                f"{new / (time.monotonic() - start):.0f} new tok/s",
                flush=True,
            )
    rms = (sum(r["mean_square"] * len(r["indexes"]) for r in records) / len(rows)) ** 0.5
    if not 1e-6 < rms < 1e6:
        raise ValueError("Unusable feature normalization")
    manifest = dict(
        recipe=recipe,
        rows=len(rows),
        tokens=total,
        padded=sum(r["padded"] for r in records),
        bytes=sum(r["bytes"] for r in records),
        scale=1.0 / rms,
        seconds=round(sum(r["seconds"] for r in records), 3),
        batches=records,
    )
    atomic_json(folder / "complete.json", manifest)
    print(f"{source} finished {len(rows):,} rows, {total:,} tokens, {seen_gb:.2f} GB", flush=True)
    return manifest


def compact(model, spec: LoRAConfig, head: Readout, scale, adapter=None):
    """Release the frozen prefix before expanding a handful of GPT-OSS expert layers."""
    start = boundary(model, spec.depth)
    if not torch.equal(
        model.projection.weight[head.tokens.to(model.projection.weight.device)].cpu(), head.base
    ):
        raise ValueError("Readout does not match this checkpoint")
    for i in range(start):
        model.body.layers[i] = nn.Identity()
    model.body.embed_tokens = nn.Identity()
    gc.collect()
    if model.projection.weight.is_cuda:
        torch.cuda.empty_cache()
    output = load_head(head, scale, adapter)
    return Decoder(model, spec, output, head.tokens, densify=model.name == "gpt-oss")


@torch.no_grad()
def parity(decoder, collections: Iterable[Dataset], *, all_batches=False):
    """A fresh model must reproduce its frozen native forward before any update."""
    results = []
    device = decoder.projection.weight.device
    for collection in collections:
        n = len(collection.batches)
        selected = range(n) if all_batches else sorted({0, n // 2, n - 1})
        for i in selected:
            batch = collection.batches[i].read(device)
            reference = batch["reference"].float()
            actual = decoder.hidden(batch).float()
            error = float((actual - reference).norm() / reference.norm().clamp_min(1e-6))
            maximum = float((actual - reference).abs().max())
            if not 0 <= error < 0.01:
                raise ValueError(f"Final decoder blocks diverge from native model, error {error}")
            results.append(
                dict(
                    source=collection.signature["manifest_sha256"],
                    part=i,
                    relative_error=error,
                    max_abs=maximum,
                )
            )
    return results
