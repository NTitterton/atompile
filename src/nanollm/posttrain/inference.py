"""One-token design inference from the portable PEFT adapter and pinned backbone."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from atompile.fetch import digest

from .adapter import SparseLoRA, cap
from .backbone import load, metadata
from .decoder import Decoder, LoRAConfig
from .encode import ACTIONS
from .text import MODELS, Encoding


def _config(folder, model, spec):
    config = json.loads((folder / "adapter_config.json").read_bytes())
    source = metadata(model.name)
    if (
        config.get("peft_type") != "LORA"
        or config["base_model_name_or_path"] != source["model"]
        or config.get("revision") != source["revision"]
        or config["r"] != spec.rank
        or config["lora_alpha"] != spec.alpha
        or config["bias"] != "none"
        or config["rank_pattern"] != config["alpha_pattern"]
        or set(config["rank_pattern"]) != {"lm_head"}
        or config.get("fan_in_fan_out")
        or config.get("use_rslora")
    ):
        raise ValueError("Incompatible PEFT adapter")
    return config


def read_factors(folder, model, decoder):
    """Unpack one PEFT checkpoint without touching any live transformer parameters."""
    config = _config(folder, model, decoder.spec)
    tokens = decoder.tokens.cpu()
    if config["rank_pattern"]["lm_head"] != len(decoder.action.A):
        raise ValueError("Wrong output projection rank")
    adapter = load_file(folder / "adapter_model.safetensors")
    weights = {}
    for name in [*decoder.adapters, "lm_head"]:
        for factor in ("A", "B"):
            key = f"base_model.model.{name}.lora_{factor}.weight"
            weights[name + "." + factor] = adapter.pop(key)
    if adapter:
        raise ValueError("Unexpected adapter keys")
    vector = weights["lm_head.B"]
    if vector.shape[0] != model.projection.out_features:
        raise ValueError("Wrong vocabulary")
    weights["lm_head.B"] = vector[tokens]
    if torch.count_nonzero(vector.index_fill(0, tokens, 0)):
        raise ValueError("Found updates outside the action vocabulary")
    return weights


def read_peft(folder, model, tokens, spec):
    """Load only this project's explicitly named attention and sparse language updates."""
    config = _config(folder, model, spec)
    output = SparseLoRA(
        model.width, config["rank_pattern"]["lm_head"], model.softcap, outputs=len(tokens)
    )
    decoder = Decoder(model, spec, output, tokens)
    decoder.restore(read_factors(folder, model, decoder))
    return decoder.eval().requires_grad_(False)


def rank(raw_logits, ids, actions, keep):
    """Return conditional choices and mass under unconstrained next-token sampling."""
    if (
        len(set(actions)) != len(actions)
        or len(actions) != len(ids)
        or len(set(ids)) != len(ids)
        or not 1 <= keep <= len(ids)
        or raw_logits.ndim != 1
        or min(ids) < 0
        or max(ids) >= len(raw_logits)
        or not torch.isfinite(raw_logits).all()
    ):
        raise ValueError("Invalid action set or logits")
    offered = raw_logits[ids].float()
    order = torch.argsort(offered, descending=True, stable=True)[:keep].tolist()
    probs = offered.softmax(-1)
    mass = torch.exp(offered.logsumexp(-1) - raw_logits.float().logsumexp(-1)).clamp(max=1)
    return dict(
        moves=[actions[j] for j in order],
        probabilities=probs[order].tolist(),
        legal_mass=float(mass),
        unconstrained_top_is_legal=int(raw_logits.argmax()) in ids,
    )


class Designer:
    def __init__(self, model, decoder, codec):
        self.model = model
        self.decoder = decoder
        self.codec = codec
        self.device = model.projection.weight.device

    @classmethod
    def open(cls, folder: Path, *, assembly=False, stream_experts=False):
        filename = "assembly.json" if assembly else "designer.json"
        manifest = json.loads((folder / filename).read_bytes())
        name = manifest["model"]
        if (
            name not in MODELS
            or (assembly and manifest.get("format") != "assembly-v1")
            or manifest["revision"] != metadata(name)["revision"]
            or any(
                digest(folder / key) != manifest["files"][key]
                for key in ("adapter_model.safetensors", "adapter_config.json")
            )
        ):
            raise ValueError("Wrong backbone or damaged adapter")
        spec = LoRAConfig(**manifest["attention"])
        codec = Encoding(name)
        tokens = torch.tensor([codec.single(k) for k in ACTIONS])
        if tokens.tolist() != manifest["token_ids"]:
            raise ValueError("Tokenizer changed")
        if stream_experts:
            if name != "gpt-oss":
                raise ValueError("Only GPT-OSS supports streaming")
            from . import stream_experts as streaming

            model = streaming.load()
        else:
            torch.cuda.set_per_process_memory_fraction(0.80)
            model = load(name)
        decoder = read_peft(folder, model, tokens, spec)
        return cls(model, decoder, codec)

    @torch.no_grad()
    def logits(self, prompt):
        seq = self.codec.prompt(prompt)
        if not 1 <= len(seq) <= 4096:
            raise ValueError("Empty prompt or input above the deployment limit")
        h = self.model.hidden(torch.tensor([seq], device=self.device))[:, -1]
        z = self.model.projection(h).float()
        answers = self.decoder.action(h, z.index_select(-1, self.decoder.tokens))
        output = cap(z, self.model.softcap)
        output[:, self.decoder.tokens] = answers
        return output[0]

    def predict(self, prompt, actions, keep=5):
        if any(a not in ACTIONS for a in actions):
            raise ValueError("Only listed design codes and choice letters can be scored")
        ids = [self.codec.single(a) for a in actions]
        return rank(self.logits(prompt), ids, actions, min(len(actions), keep))
