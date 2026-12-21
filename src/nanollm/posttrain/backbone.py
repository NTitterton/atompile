"""Load the two released checkpoints on a single Spark with no remote modeling code."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

LOCK = Path("configs/models.json")
CHECKPOINTS = Path(".local/checkpoints")


def metadata(name):
    return json.loads(LOCK.read_text())[name]


def checkpoint(name, root=CHECKPOINTS, *, weights=True):
    model = metadata(name)
    folder = root / name / model["revision"]
    for key, item in model["files"].items():
        if not weights and key.endswith(".safetensors"):
            continue
        if (folder / key).stat().st_size != item["bytes"]:
            raise ValueError(f"Wrong size for {name}/{key}")
    return folder


@dataclass
class Backbone:
    name: str
    body: nn.Module
    projection: nn.Linear
    softcap: float

    def __post_init__(self):
        self.body.eval().requires_grad_(False)
        self.projection.eval().requires_grad_(False)
        if any(
            x.is_meta
            for x in (*self.body.parameters(), *self.body.buffers(), self.projection.weight)
        ):
            raise ValueError("A model tensor was never loaded")

    @property
    def width(self):
        return self.projection.in_features

    @torch.no_grad()
    def hidden(self, tokens):
        # Right-padded causal batches. Only positions before the padding are consumed.
        return self.body(input_ids=tokens, use_cache=False, return_dict=True).last_hidden_state

    def logits(self, hidden):
        out = self.projection(hidden).float()
        if self.softcap:
            out = self.softcap * torch.tanh(out / self.softcap)
        return out


def load(name, root=CHECKPOINTS):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "0"
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    from transformers import AutoConfig

    folder = checkpoint(name, root)
    conf = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if name == "inkling":
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopForConditionalGeneration,
        )

        # These releases use the bundled Inkling2LoopDequantizeExperts converter.
        # There is no separate ModelOpt runtime in this path.
        if conf.quantization_config["quant_method"] != "modelopt":
            raise ValueError("Unexpected quantizer")
        del conf.quantization_config
        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
            folder,
            config=conf,
            device_map={"": "cuda:0"},
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="eager",
            experts_implementation="grouped_mm",
            output_loading_info=True,
            use_kernels=False,
        )
        bad = {key: values for key, values in info.items() if values}
        if bad:
            raise ValueError(f"Unexpected Inkling load results: {str(bad)[:1400]}")
        return Backbone(
            name,
            model.model.language_model,
            model.lm_head,
            conf.text_config.final_logit_softcapping,
        )
    if name == "gpt-oss":
        from .packed import gpt_oss

        model = gpt_oss(folder, conf)
        return Backbone(name, model.model, model.lm_head, 0.0)
    raise ValueError(name)
