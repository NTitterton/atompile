"""Cache prompt-only forward passes for exact repeated updates of a sparse LM-head LoRA."""

from __future__ import annotations

import hashlib
import json
import string
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest

from .backbone import load, metadata
from .text import Encoding

ACTIONS = tuple(string.ascii_uppercase) + tuple(f"{i:03d}" for i in range(1000))
ACTION_ID = {a: i for i, a in enumerate(ACTIONS)}
CACHE_VERSION = "head-prompt-v1"


def signature(name):
    h = hashlib.sha256()
    for src in (
        "text.py",
        "backbone.py",
        "encode.py",
        *(["packed.py"] if name == "gpt-oss" else []),
    ):
        h.update(Path(__file__).with_name(src).read_bytes())
    return {
        "model": name,
        "revision": metadata(name)["revision"],
        "encoding": CACHE_VERSION,
        "code": h.hexdigest(),
        "action_set": hashlib.sha256(json.dumps(ACTIONS).encode()).hexdigest(),
    }


def save(tensors, path):
    tmp = path.with_suffix(".partial")
    save_file({k: v.cpu().contiguous() for k, v in tensors.items()}, str(tmp))
    tmp.replace(path)


def token_batches(indexed, token_budget):
    buf = []
    for i, seq in indexed:
        if len(seq) > token_budget:
            raise ValueError("Prompt larger than batch capacity")
        if (len(buf) + 1) * len(seq) > token_budget:
            yield buf
            buf = []
        buf.append((i, seq))
    if buf:
        yield buf


@torch.no_grad()
def represent(model, codec, sequences, allowed):
    lengths = [len(s) for s in sequences]
    batch = [s + [codec.pad] * (max(lengths) - len(s)) for s in sequences]
    data = torch.tensor(batch, dtype=torch.long, device=model.projection.weight.device)
    h = model.hidden(data)
    ends = torch.tensor(lengths, device=data.device) - 1
    states = h[torch.arange(len(batch), device=data.device), ends].contiguous()
    logits = model.logits(states)
    # Only ACTIONS may have a nonzero adapter row. The remaining logits are frozen,
    # so one cached log-partition term gives the exact full-vocabulary denominator.
    logits[:, allowed] = -torch.inf
    background = logits.logsumexp(dim=-1)
    if not torch.isfinite(background).all() or not torch.isfinite(states).all():
        raise ValueError("Nonfinite hidden state or normalization")
    return states.cpu(), background.cpu()


class Encoder:
    def __init__(self, name, budget, output):
        self.codec = Encoding(name)
        self.name = name
        self.budget = budget
        self.folder = output / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.signature = signature(name)

    def start(self):
        if self.model is not None:
            return
        self.model = load(self.name)
        allowed = [self.codec.single(a) for a in ACTIONS]
        if len(set(allowed)) != len(allowed):
            raise ValueError("Duplicate legal token")
        self.allowed = torch.tensor(allowed, dtype=torch.long, device="cuda")
        head = self.model.projection.weight
        readout = {
            "tokens": self.allowed,
            "base": head[self.allowed],
            "softcap": torch.tensor([self.model.softcap]),
            "vocab": torch.tensor([head.shape[0]]),
        }
        path = self.folder / "readout.safetensors"
        if path.exists():
            old = load_file(path)
            if any(not torch.equal(v.cpu(), old[k]) for k, v in readout.items()):
                raise ValueError("Changed output head")
        else:
            save(readout, path)
        print(
            f"Loaded {self.name}, {self.model.width} features, {torch.cuda.memory_allocated() / 1e9:.2f} GB",
            flush=True,
        )

    def encode(self, path, *, block=512):
        data = list(examples([path]))
        if len(set(ex.id for ex in data)) != len(data) or not data:
            raise ValueError("Empty or repeated inputs")
        if any(a not in ACTION_ID for ex in data for a in ex.actions):
            raise ValueError("Unrecognized response")
        seqs = sorted(
            [(i, self.codec.prompt(ex.prompt)) for i, ex in enumerate(data)],
            key=lambda pair: len(pair[1]),
        )
        identity = dict(
            **self.signature,
            input_sha256=digest(path),
            rows=len(data),
            prompt_tokens=sum(len(s) for _, s in seqs),
            block=block,
            batch_budget=self.budget,
        )
        folder = self.folder / identity["input_sha256"][:20]
        folder.mkdir(parents=True, exist_ok=True)
        recipe = folder / "recipe.json"
        if recipe.is_file() and json.loads(recipe.read_bytes()) != identity:
            raise ValueError("Incompatible partial run. Choose a fresh output directory.")
        atomic_json(recipe, identity)
        print(path, identity["prompt_tokens"], "tokens", flush=True)
        start = time.monotonic()
        completed = 0
        stats = []
        for offset in range(0, len(data), block):
            chunk = seqs[offset : offset + block]
            piece = folder / f"{offset:06d}.safetensors"
            proof = piece.with_suffix(".json")
            if piece.is_file() and proof.is_file():
                desc = json.loads(proof.read_bytes())
                if digest(piece) != desc["sha256"]:
                    raise ValueError("Corrupted chunk")
                stats.append(desc)
                continue
            self.start()
            indices = []
            states = []
            other = []
            tick = time.monotonic()
            n = 0
            for batch in token_batches(chunk, self.budget):
                idx, sequences = zip(*batch, strict=True)
                h, logz = represent(self.model, self.codec, list(sequences), self.allowed)
                indices.extend(idx)
                states.append(h)
                other.append(logz)
                n += sum(map(len, sequences))
            save(
                {
                    "index": torch.tensor(indices),
                    "hidden": torch.cat(states),
                    "other_log_z": torch.cat(other),
                },
                piece,
            )
            desc = dict(
                file=piece.name,
                sha256=digest(piece),
                count=len(chunk),
                tokens=n,
                seconds=round(time.monotonic() - tick, 3),
                peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
            )
            atomic_json(proof, desc)
            completed += n
            stats.append(desc)
            print(
                f"{path} {offset + len(chunk)}/{len(data)}. {completed:,} new tokens, {completed / (time.monotonic() - start):.0f} tok/s, {desc['peak_gb']} GB peak",
                flush=True,
            )
        if sum(s["count"] for s in stats) != len(data):
            raise ValueError("Row accounting failed")
        atomic_json(
            folder / "complete.json",
            dict(**identity, shards=stats, head_sha256=digest(self.folder / "readout.safetensors")),
        )
