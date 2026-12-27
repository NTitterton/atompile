"""Convert the exact supervised and self-play factors to PEFT on CPU."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain import backbone, decoder, text
from nanollm.rival import game, program

from . import head, study

WORD_PIN = "8b59c1dd2dfb86ee48ed750d1c782cdd9e57ba2d1736798cb98b012450e88e67"
VOCAB = 201088
WIDTH = 2880
LAYER = 35
PARAMETERS = 851776
PATHS = {"league": ".", "sft": "imitation"}


def architecture(ids):
    cfg = study.settings()
    if len(ids) != head.WORDS or fingerprint(ids) != WORD_PIN:
        raise ValueError("Changed 000–060 token IDs for the pinned GPT-OSS checkpoint")
    return dict(
        model=backbone.metadata("gpt-oss")["model"],
        revision=cfg["revision"],
        layer=LAYER,
        width=WIDTH,
        vocab=VOCAB,
        training=cfg["tuning"],
        trainable=PARAMETERS,
        paths=PATHS,
        grammar=dict(
            fields=list(program.FIELDS),
            faults=list(program.FAULTS),
            token_ids=ids,
            legal=[list(v) for v in program.domains()],
            motion=game.settings()["design"],
            text="Exactly six adjacent three-digit numbers. Read each field under its own mask.",
            template=text.Encoding.render(SimpleNamespace(name="gpt-oss"), "{prompt}"),
        ),
    )


def input_output():
    for letter, columns, rows in (
        ("q", WIDTH, 4096),
        ("k", WIDTH, 512),
        ("v", WIDTH, 512),
        ("o", 4096, WIDTH),
    ):
        yield decoder.projection_path("gpt-oss", LAYER, letter), columns, rows
    yield "lm_head", WIDTH, VOCAB


def shapes():
    tuning = study.settings()["tuning"]
    result = {}
    for path, cols, rows in input_output():
        last = path == "lm_head"
        rank = tuning["width" if last else "rank"]
        result[path + ".A"] = (rank, cols)
        result[path + ".B"] = (head.WORDS if last else rows, rank)
    return result


def check_weights(factors):
    if (
        {k: tuple(t.shape) for k, t in factors.items()} != shapes()
        or sum(t.numel() for t in factors.values()) != PARAMETERS
        or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in factors.values())
    ):
        raise ValueError("Wrong parameter names, dimensions or values for the repair model")
    return factors


def compact(root, name, *, layout=PATHS):
    if name not in layout or re.fullmatch(r"[a-z]+", name) is None:
        raise ValueError("Expected a supervised or league checkpoint")
    return root / "compact" / (name + ".safetensors")


class Stored:
    """Expose the same export fields as a live decoder, without allocating the backbone."""

    def __init__(self, weights, tokens):
        options = study.settings()["tuning"]
        self.name = "gpt-oss"
        self.spec = decoder.LoRAConfig(1, options["rank"], options["alpha"])
        self.factors = check_weights(weights)
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.projection = SimpleNamespace(out_features=VOCAB)
        self.action = SimpleNamespace(A=weights["lm_head.A"])
        self.adapters = [key for key, _, _ in input_output() if key != "lm_head"]

    def weights(self):
        # Decoder.weights has already absorbed the input scale in lm_head.A.
        # The export routine replaces the compact B, so give it a fresh mapping.
        return dict(self.factors)


def write(root, paths, tokens, *, layout=PATHS):
    info = dict(architecture(tokens), paths=layout)
    if (
        set(paths) != set(layout)
        or list(layout.values()).count(".") != 1
        or any(
            not re.fullmatch(r"[a-z]+", k) or (d != "." and not re.fullmatch(r"[a-z]+", d))
            for k, d in layout.items()
        )
        or len(set(layout.values())) != len(layout)
    ):
        raise ValueError("Expected one named checkpoint per export directory")
    for name, subdir in layout.items():
        bytefile = paths[name]
        stored = Stored(load_file(bytefile), tokens)
        decoder.Decoder.export(stored, root / subdir)
        copy = compact(root, name, layout=layout)
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(bytefile.read_bytes())
    return info


def validate_peft(folder, weights, info):
    config = json.loads((folder / "adapter_config.json").read_bytes())
    names = list(input_output())
    tuning = info["training"]
    rank = {"lm_head": tuning["width"]}
    matcher = "(?:" + "|".join(re.escape(name) for name, _, _ in names) + ")"
    if config != dict(
        base_model_name_or_path=info["model"],
        revision=info["revision"],
        peft_type="LORA",
        task_type="CAUSAL_LM",
        r=tuning["rank"],
        lora_alpha=tuning["alpha"],
        lora_dropout=0.0,
        bias="none",
        inference_mode=True,
        fan_in_fan_out=False,
        rank_pattern=rank,
        alpha_pattern=rank,
        target_modules=matcher,
    ):
        raise ValueError("Incorrect PEFT target, rank, scale or model revision")
    full = load_file(folder / "adapter_model.safetensors")
    for key, expected in weights.items():
        projection, side = key.rsplit(".", 1)
        tensor = full.pop(f"base_model.model.{projection}.lora_{side}.weight", None)
        if tensor is None or tensor.dtype != expected.dtype:
            raise ValueError("Missing or downcast LoRA tensor")
        if key == "lm_head.B":
            ids = torch.tensor(info["grammar"]["token_ids"])
            if tuple(tensor.shape) != (VOCAB, tuning["width"]) or torch.count_nonzero(
                tensor
            ) != torch.count_nonzero(expected):
                raise ValueError("Unexpected output rows in expanded PEFT model")
            tensor = tensor[ids]
        if not torch.equal(tensor, expected):
            raise ValueError("PEFT weights disagree with the chosen compact model")
    if full:
        raise ValueError("Extra weights in PEFT model")


def read(root, info, models, *, layout=PATHS):
    if info != dict(architecture(info["grammar"]["token_ids"]), paths=layout):
        raise ValueError("Changed model architecture or constrained edit language")
    factors = {}
    for name, subdir in layout.items():
        path = compact(root, name, layout=layout)
        if digest(path) != models[name]:
            raise ValueError("Different compact weights from the frozen deployment")
        factors[name] = check_weights(load_file(path))
        validate_peft(root / subdir, factors[name], info)
    return factors
