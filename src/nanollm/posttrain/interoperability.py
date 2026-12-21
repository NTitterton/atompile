"""Compare the PEFT reader with the project's sparse readout on an identical base model."""

from __future__ import annotations

import hashlib
import json
import math

import torch

from atompile.fetch import digest

from .backbone import Backbone
from .decoder import LoRAConfig
from .inference import Designer, rank, read_peft


def fingerprint(sample):
    return hashlib.sha256(
        json.dumps(sample, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def summarize(sample, standard, native):
    if standard.shape != native.shape or standard.ndim != 1:
        raise ValueError("Mismatched vocabularies")
    fields = []
    for key, actions, ids in zip(
        sample["fields"], sample["menus"], sample["allowed_token_ids"], strict=True
    ):
        a, b = [rank(row, ids, actions, min(5, len(ids))) for row in (standard, native)]
        p, q = [row[ids].double().softmax(0) for row in (standard, native)]
        fields.append(
            dict(
                field=key,
                choices=len(ids),
                peft=a,
                native=b,
                same_top_one=a["moves"][0] == b["moves"][0],
                total_variation=float((p - q).abs().sum() * 0.5),
            )
        )
    return dict(
        prompt_tokens=len(sample["input_ids"]),
        example_sha256=fingerprint(sample),
        maximum_absolute_logit_difference=float((standard - native).abs().max()),
        same_greedy_action=all(item["same_top_one"] for item in fields),
        fields=fields,
    )


def joint_readout(sample, logits, menu):
    """The complete-program policy chooses by a sum of five field log probabilities."""
    if len(menu["indices"]) != 16 or any(len(row) != 5 for row in menu["indices"]):
        raise ValueError("Expected 16 complete programs")
    scores = [logits[ids].float().log_softmax(0).tolist() for ids in sample["allowed_token_ids"]]
    logp = [
        math.fsum(field[k] for field, k in zip(scores, row, strict=True)) for row in menu["indices"]
    ]
    probabilities = torch.tensor(logp, dtype=torch.float64).softmax(0).tolist()
    if not all(math.isfinite(p) for p in probabilities):
        raise ValueError("Nonfinite program probability")
    first = probabilities.index(max(probabilities))
    return dict(index=first, codes=menu["codes"][first], probabilities=probabilities)


def joint_report(sample, standard, native, menu):
    left, right = [joint_readout(sample, row, menu) for row in (standard, native)]
    delta = (
        math.fsum(
            abs(x - y) for x, y in zip(left["probabilities"], right["probabilities"], strict=True)
        )
        / 2
    )
    return dict(
        programs_sha256=fingerprint(menu),
        peft=left,
        native=right,
        same_top_one=left["index"] == right["index"],
        total_variation=delta,
    )


def check_joint(menu, joint):
    if joint["programs_sha256"] != fingerprint(menu):
        raise ValueError("Different menu for joint predictions")
    groups = joint["peft"], joint["native"]
    for group in groups:
        p = group["probabilities"]
        if (
            len(p) != 16
            or not all(0 <= x <= 1 for x in p)
            or not math.isclose(math.fsum(p), 1.0, abs_tol=1e-10)
            or group["index"] != p.index(max(p))
            or group["codes"] != menu["codes"][group["index"]]
        ):
            raise ValueError("Invalid joint predictions")
    delta = (
        math.fsum(
            abs(a - b)
            for a, b in zip(groups[0]["probabilities"], groups[1]["probabilities"], strict=True)
        )
        / 2
    )
    if joint["total_variation"] != delta or joint["same_top_one"] != (
        groups[0]["index"] == groups[1]["index"]
    ):
        raise ValueError("Invalid joint comparison")


@torch.no_grad()
def compare(model, folder, info, sample, codec):
    """Use one copy of the weights. Remove the ordinary PEFT modules without merging."""
    import peft

    if info["model"] != "gpt-oss" or codec.prompt(sample["prompt"]) != sample["input_ids"]:
        raise ValueError("Unexpected model or prompt")
    if [list(map(codec.single, m)) for m in sample["menus"]] != sample["allowed_token_ids"] or any(
        digest(folder / key) != value for key, value in info["files"].items()
    ):
        raise ValueError("Changed menu or files")
    x = torch.tensor([sample["input_ids"]], device=model.lm_head.weight.device)
    peft_model = peft.PeftModel.from_pretrained(
        model, str(folder.resolve()), local_files_only=True
    ).eval()
    last = []

    def observe(module, inputs):
        last.append(inputs[0][0, -1].detach().clone())

    hook = peft_model.get_base_model().lm_head.register_forward_pre_hook(observe)
    try:
        hf = peft_model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1]
    finally:
        hook.remove()
    base = peft_model.unload().eval()
    if len(last) != 1 or any("lora_" in k for k, _ in base.named_parameters()):
        raise ValueError("Could not restore the original backbone")
    backbone = Backbone("gpt-oss", base.model, base.lm_head, 0.0)
    tokens = torch.tensor(info["token_ids"])
    decoder = read_peft(folder, backbone, tokens, LoRAConfig(**info["attention"]))
    designer = Designer(backbone, decoder, codec)
    own = []

    def observe_native(module, inputs):
        own.append(inputs[0][0].detach().clone())

    hook = base.lm_head.register_forward_pre_hook(observe_native)
    try:
        native = designer.logits(sample["prompt"])
    finally:
        hook.remove()
    if len(own) != 1 or not torch.isfinite(hf).all() or not torch.isfinite(native).all():
        raise ValueError("Invalid predictions")
    z = hf.float()
    native = native.float()
    # PEFT casts the low-rank result back to the original projection dtype.
    quantized = native.to(hf.dtype).float()
    extra = {}
    if "archive" in info["choice"]:
        from nanollm.library.publication import programs

        menu = programs(json.loads((folder / "library.json").read_bytes()), sample)
        extra["joint"] = joint_report(sample, z, native, menu)
    return dict(
        version="adapter-forward-v1",
        weights=info["files"],
        selected=info["choice"]["recommended"],
        revision=info["revision"],
        peft_version=peft.__version__,
        torch_version=str(torch.__version__),
        peft_output_dtype=str(hf.dtype),
        vocabulary=len(z),
        last_hidden_max_absolute_difference=float((own[0].float() - last[0].float()).abs().max()),
        maximum_difference_at_peft_precision=float((z - quantized).abs().max()),
        **summarize(sample, z, native),
        **extra,
    )
