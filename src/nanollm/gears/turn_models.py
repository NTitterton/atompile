"""Offline placement policies trained against other designers or disturbance selectors."""

from __future__ import annotations

import numpy as np

from atompile import resources

from . import turn_arrays as ta
from .coordinate_inputs import parse
from .coordinate_picker import CoordinatePicker

POLICIES = {
    "short-sft": "c3de211f636bbd81e10eafb36ee1c0d4bcbdd92ddb24dce6549c2939438b91c4",
    "short-league": "275f17c49c29cd6c678955c15c08892b5620c99a88511a276074fc75d1bcb809",
    "short-direct": "e4962111148fc38f6e4811a9891d7135d4d7ebe74f7066e8f987e65e1104dcaa",
    "short-uniform": "5280feffc791c24e8764ffb8a55fa497e7bdc7ba9155e20a04338c775355a716",
    "short-global": "542d2cd94e8a5ee154be1d8c7f221d6ff8640d1545b38127f04841331adbaa02",
    "short-conditional": "654954bc7b0a1523c77030cf4b363a9cb679bc3fa2958d141e68abd7da9694f4",
    "short-oracle": "2c23aa9276ee86853c43e4d9ac110567bed03ee7dab82dfe7db619baee774a08",
}


def load(name):
    if name not in POLICIES:
        raise ValueError("Choose a registered geometry policy")
    stage, method = name.split("-", 1)
    path = resources.GEAR_LOOKUP.with_name(f"turn-{stage}-geometry-{method}.safetensors")
    return CoordinatePicker.open(path, mode="geometry", sha256=POLICIES[name])


def decisions(rows, name):
    inputs = [r["prompt"] for r in rows]
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or any(
        ta.fingerprint(text) != i for text, i in zip(inputs, ids, strict=True)
    ):
        raise ValueError("Expected unique request IDs matching the printed prompts")
    p = load(name).predict(inputs)
    return {k: ta.CODES[int(j)] for k, j in zip(ids, p.round(10).argmax(-1), strict=True)}


def design(text, name, limit=3):
    if type(limit) is not int or not 1 <= limit <= ta.N:
        raise ValueError("Expected between 1 and 75 suggestions")
    request = parse(text)
    p = load(name).predict([text])[0]
    indices = np.argsort(-p.round(10), kind="stable")[:limit]
    poses = request.poses

    def chosen(i):
        d, h, t = poses[i]
        return dict(
            code=ta.CODES[i],
            probability=float(p[i]),
            span_angstrom=float(d),
            axial_angstrom=float(h),
            tooth_offset=int(t),
        )

    return dict(
        id=ta.fingerprint(text),
        mesh=request.mesh,
        prompt=text,
        policy=name,
        sha256=POLICIES[name],
        ranked=[chosen(i) for i in indices],
    )
