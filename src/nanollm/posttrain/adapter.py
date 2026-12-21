"""Sparse output-projection LoRA and replay of checked, prompt-only forward passes."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest
from atompile.tasks import Example

from .backbone import metadata
from .encode import ACTION_ID, ACTIONS, save, signature
from .text import Encoding

NUM_OUTPUTS = len(ACTIONS)


@dataclass
class Readout:
    base: torch.Tensor
    tokens: torch.Tensor
    vocab: int
    softcap: float

    @classmethod
    def load(cls, folder):
        f = load_file(folder / "readout.safetensors")
        codec = Encoding(folder.name)
        ids = torch.tensor([codec.single(a) for a in ACTIONS])
        vocab, softcap = int(f["vocab"].item()), float(f["softcap"].item())
        if (
            not torch.equal(f["tokens"], ids)
            or f["base"].ndim != 2
            or len(f["base"]) != len(ACTIONS)
            or ids.unique().numel() != len(ids)
            or not 0 <= ids.min() <= ids.max() < vocab
            or not torch.isfinite(f["base"]).all()
            or not 0 <= softcap <= 100
        ):
            raise ValueError("Bad language-model projection")
        return cls(f["base"], ids, vocab, softcap)

    def native(self, hidden):
        # Round to the original projection dtype before applying the adapter,
        # as in Backbone.logits. Keep the LoRA residual and log partition in FP32.
        return (hidden.float() @ self.base.float().T).to(self.base.dtype).float()


@dataclass
class Replay:
    rows: list[Example]
    hidden: torch.Tensor
    other: torch.Tensor
    info: list[dict]

    @classmethod
    def read(cls, folder: Path, paths, split, head: Readout):
        hidden, other, rows, info = [], [], [], []
        head_hash = digest(folder / "readout.safetensors")
        fingerprint = signature(folder.name)
        for path in paths:
            key = digest(path)
            source = folder / key[:20]
            batch = list(examples([path]))
            manifest = json.loads((source / "complete.json").read_bytes())
            identity = json.loads((source / "recipe.json").read_bytes())
            expected = dict(**fingerprint, input_sha256=key, rows=len(batch))
            if (
                not batch
                or any(ex.split != split for ex in batch)
                or any(identity.get(k) != v for k, v in expected.items())
                or any(manifest.get(k) != v for k, v in identity.items())
                or manifest["head_sha256"] != head_hash
            ):
                raise ValueError(f"Incompatible forward pass for {path}")
            width = head.base.shape[1]
            h = torch.empty((len(batch), width), dtype=head.base.dtype)
            z = torch.empty(len(batch))
            seen = torch.zeros(len(batch), dtype=torch.bool)
            count, tokens, seconds = 0, 0, 0.0
            for part in manifest["shards"]:
                if part["file"] != f"{count:06d}.safetensors":
                    raise ValueError("Mismatched feature offset")
                p = source / part["file"]
                if digest(p) != part["sha256"]:
                    raise ValueError("Damaged feature shard")
                f = load_file(p)
                ids = f["index"]
                n = part["count"]
                if (
                    n <= 0
                    or ids.shape != (n,)
                    or ids.dtype != torch.long
                    or ids.unique().numel() != n
                    or not 0 <= ids.min() <= ids.max() < len(batch)
                    or seen[ids].any()
                    or f["hidden"].shape != (n, width)
                    or f["other_log_z"].shape != (n,)
                ):
                    raise ValueError("Misaligned or duplicate feature rows")
                h[ids], z[ids], seen[ids] = f["hidden"], f["other_log_z"], True
                count += n
                tokens += part["tokens"]
                seconds += part["seconds"]
            if (
                not seen.all()
                or count != len(batch)
                or tokens != identity["prompt_tokens"]
                or not torch.isfinite(h).all()
                or not torch.isfinite(z).all()
            ):
                raise ValueError("Invalid or incomplete hidden state cache")
            rows.extend(batch)
            hidden.append(h)
            other.append(z)
            info.append(
                dict(
                    file=path.as_posix(),
                    input=key,
                    rows=count,
                    tokens=tokens,
                    seconds=round(seconds, 3),
                    features=digest(source / "complete.json"),
                )
            )
        if len({r.id for r in rows}) != len(rows):
            raise ValueError("Repeated input within split")
        return cls(rows, torch.cat(hidden), torch.cat(other), info)


def check_disjoint(train, validation, play=None):
    if {r.group for r in train.rows} & {r.group for r in validation.rows}:
        raise ValueError("Validation group in training data")
    all_rows = train.rows + validation.rows
    if play:
        if not {r.group for r in play.rows} <= {r.group for r in train.rows}:
            raise ValueError("Self-play outside training groups")
        all_rows += play.rows
        from .arena import decode
        from .briefs import operating_point

        def points(rows):
            return {operating_point(decode(ex)) for ex in rows if ex.task in ("gear", "bearing")}

        if points(train.rows) & points(play.rows):
            raise ValueError("Self-play repeats nominal teaching conditions")
    if len({r.id for r in all_rows}) != len(all_rows):
        raise ValueError("Prompt repeated between splits")


def targets(rows, device):
    allowed = torch.zeros((len(rows), len(ACTIONS)), dtype=torch.bool)
    correct = []
    for i, ex in enumerate(rows):
        allowed[i, [ACTION_ID[a] for a in ex.actions]] = True
        correct.append(ACTION_ID[ex.answer])
    return allowed.to(device), torch.tensor(correct, device=device)


def cap(logits, softcap):
    return softcap * torch.tanh(logits / softcap) if softcap else logits


def cross_entropy(logits, other_log_z, allowed, y, full_weight):
    """Rowwise constrained CE mixed with full-vocabulary CE by exact marginalization."""
    selected = logits.gather(1, y[:, None]).squeeze(1)
    log_z = torch.logaddexp(logits.logsumexp(-1), other_log_z)
    legal = logits.masked_fill(~allowed, -torch.inf).logsumexp(-1)
    return (1.0 - full_weight) * (legal - selected) + full_weight * (log_z - selected)


class SparseLoRA(nn.Module):
    """W' = W + B A. The nonlisted rows of B are fixed at zero."""

    def __init__(self, width, rank, softcap, *, scale=1.0, outputs=NUM_OUTPUTS):
        super().__init__()
        if not (0 < scale < 1e6 and 1 <= rank <= width):
            raise ValueError("Bad adapter dimensions")
        self.A = nn.Parameter(torch.empty(rank, width))
        self.B = nn.Parameter(torch.zeros(outputs, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.softcap = softcap
        self.scale = scale

    def forward(self, hidden, native):
        residual = F.linear(F.linear(hidden.float(), self.A), self.B) * self.scale
        return cap(native + residual, self.softcap)

    def matrices(self):
        # Absorb the constant training input normalization in the exported matrix.
        return {"A": self.A.detach().cpu() * self.scale, "B": self.B.detach().cpu()}

    def checkpoint(self, path):
        path.parent.mkdir(exist_ok=True, parents=True)
        save(self.matrices(), path)

    @classmethod
    def read(cls, path, head):
        state = load_file(path)
        if state["A"].shape[1] != head.base.shape[1] or state["B"].shape[0] != len(head.base):
            raise ValueError("Wrong adapter for output head")
        model = cls(head.base.shape[1], len(state["A"]), head.softcap, outputs=len(head.base))
        model.load_state_dict(state)
        return model

    def export(self, folder, model, head):
        folder.mkdir(exist_ok=True, parents=True)
        spec = metadata(model)
        rank = self.A.shape[0]
        config = dict(
            base_model_name_or_path=spec["model"],
            revision=spec["revision"],
            peft_type="LORA",
            task_type="CAUSAL_LM",
            r=rank,
            lora_alpha=rank,
            lora_dropout=0.0,
            bias="none",
            inference_mode=True,
            fan_in_fan_out=False,
            target_modules=["lm_head"],
        )
        factors = self.matrices()
        output = torch.zeros((head.vocab, rank), dtype=factors["B"].dtype)
        output[head.tokens] = factors["B"]
        save(
            {
                "base_model.model.lm_head.lora_A.weight": factors["A"],
                "base_model.model.lm_head.lora_B.weight": output,
            },
            folder / "adapter_model.safetensors",
        )
        atomic_json(folder / "adapter_config.json", config)
