"""Record conditional token distributions and replay them on one exact observation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from atompile.fetch import atomic_json, digest


def fingerprint(data):
    content = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def groups(choices):
    return [[f"{j}{i:02d}" for i in field] for j, field in enumerate(choices)]


def record(designer, task, request, prompt, menus, manifest, target):
    """Only record observable inputs, legal choices and model outputs. Never call the reward."""
    import torch

    if target.exists():
        raise FileExistsError(target)
    info = json.loads(manifest.read_bytes())
    logits = designer.logits(prompt)
    if logits.ndim != 1 or not torch.isfinite(logits).all():
        raise ValueError("Nonfinite or incomplete predictions")
    partition = logits.double().logsumexp(0)
    top = int(logits.argmax())
    fields = []
    for menu in menus:
        tokens = [designer.codec.single(v) for v in menu]
        scores = logits[tokens]
        fields.append(
            dict(
                codes=list(menu),
                logp=scores.float().log_softmax(0).tolist(),
                mass=min(1.0, float((scores.double().logsumexp(0) - partition).exp())),
                top_is_legal=top in tokens,
            )
        )
    data = dict(
        format="single-observation-v1",
        task=task,
        request=request,
        prompt=prompt,
        fields=fields,
        model=info["model"],
        revision=info["revision"],
        adapter_sha256=digest(manifest),
        weights_sha256=info["files"]["adapter_model.safetensors"],
        checkpoint=info["choice"]["recommended"],
    )
    policy = Recorded(data, task, request)
    policy.validate(prompt, menus)
    atomic_json(target, dict(sha256=fingerprint(data), observations=data))
    return policy


class Recorded:
    """A fixed prediction for just one prompt. Rechecking the reference is mandatory."""

    def __init__(self, data, task, request):
        if (
            data["format"] != "single-observation-v1"
            or task not in {"gear", "drive", "bearing", "assembly"}
            or data["task"] != task
            or data["request"] != request
            or len(data["fields"]) != (5 if task == "assembly" else 1)
        ):
            raise ValueError("Recording is for a different request")
        mass = 0.0
        seen = set()
        for field in data["fields"]:
            codes, lp = field["codes"], field["logp"]
            if (
                not codes
                or not isinstance(field["top_is_legal"], bool)
                or len(set(codes)) != len(codes)
                or len(codes) != len(lp)
                or seen.intersection(codes)
                or not all(math.isfinite(x) and x <= 0 for x in lp)
                or abs(sum(map(math.exp, lp)) - 1) > 1e-5
                or not 0 <= field["mass"] <= 1
            ):
                raise ValueError("Invalid recorded predictions")
            mass += field["mass"]
            seen.update(codes)
        if mass > 1.000001 or sum(f["top_is_legal"] for f in data["fields"]) > 1:
            raise ValueError("Inconsistent full-vocabulary probabilities")
        self.data = data

    @classmethod
    def open(cls, path: Path, task, request):
        receipt = json.loads(path.read_bytes())
        data = receipt["observations"]
        if receipt["sha256"] != fingerprint(data):
            raise ValueError("Changed observation or predictions")
        return cls(data, task, request)

    def validate(self, prompt, menus):
        if self.data["prompt"] != prompt or [list(m) for m in menus] != [
            f["codes"] for f in self.data["fields"]
        ]:
            raise ValueError("Reference measurement or legal choices changed")
        return self.data["fields"]

    def predict(self, prompt, actions, keep=5):
        (field,) = self.validate(prompt, [actions])
        if not 1 <= keep <= len(actions):
            raise ValueError("Invalid number of alternatives")
        lp = field["logp"]
        order = sorted(range(len(actions)), key=lambda i: -lp[i])[:keep]
        return dict(
            moves=[actions[i] for i in order],
            probabilities=[math.exp(lp[i]) for i in order],
            legal_mass=field["mass"],
            unconstrained_top_is_legal=field["top_is_legal"],
        )

    def products(self, prompt, choices, budget):
        from nanollm.synthesis.design import best_products

        fields = self.validate(prompt, groups(choices))
        scores = [
            dict(zip(menu, f["logp"], strict=True)) for menu, f in zip(choices, fields, strict=True)
        ]
        return best_products(scores, budget), [f["mass"] for f in fields]
