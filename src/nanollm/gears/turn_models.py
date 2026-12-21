"""Offline placement policies trained against other designers or disturbance selectors."""

from __future__ import annotations

import numpy as np

from atompile import resources

from . import turn_arrays as ta
from .coordinate_inputs import parse
from .coordinate_picker import CoordinatePicker

POLICIES = {
    "full-sft": "057b33d26d4287454aa15d038604b14e57db31cf94765a8cc12895bf4c59da3c",
    "full-league": "3dbece67900d8fc20718c9cf09edf914739b361c4c9e2eddf08e7e5b73ef7ce8",
    "full-direct": "ba537ae6b54b5c3e0a4782bb8f5b91da478f7aaf42d0d391c5885d17be6146ee",
    "full-uniform": "582d8216271cb4d15bf1bd0d6f505039ba95938800be765328c6281c99ec1ba7",
    "full-global": "266a8e79d7132bdd12ab85196a8a4ea4cf4da236339f1133566b29a193baa0b1",
    "full-conditional": "d70a71c92986f22d37de4d84dabdff643a1001a4d7b558129ee15e0081ffccfd",
    "full-oracle": "54e21ca80fd75f889649861bbdeabee42d31d41785ff1deea00d72c50548289c",
    "short-sft": "c3de211f636bbd81e10eafb36ee1c0d4bcbdd92ddb24dce6549c2939438b91c4",
    "short-league": "275f17c49c29cd6c678955c15c08892b5620c99a88511a276074fc75d1bcb809",
    "short-direct": "e4962111148fc38f6e4811a9891d7135d4d7ebe74f7066e8f987e65e1104dcaa",
    "short-uniform": "5280feffc791c24e8764ffb8a55fa497e7bdc7ba9155e20a04338c775355a716",
    "short-global": "542d2cd94e8a5ee154be1d8c7f221d6ff8640d1545b38127f04841331adbaa02",
    "short-conditional": "654954bc7b0a1523c77030cf4b363a9cb679bc3fa2958d141e68abd7da9694f4",
    "short-oracle": "2c23aa9276ee86853c43e4d9ac110567bed03ee7dab82dfe7db619baee774a08",
}


FIELD_POLICIES = {
    "full-contact-sft": "b6dbdf5d6d6c280b8bdf8d1496bfbe943d94f16110ae40b247b412f133db1b56",
    "full-contact-league": "83d86ea3c6dc6bc4bca762f7404505a8a1de7977ebea349944ce86b89daa7d60",
    "full-contact-direct": "eb157062b5876f6bac0dac1e367358eb1cecce62852f19528ff3183469f89781",
    "short-contact-sft": "ee5400b7434c31ed4c2acec2a9c6451c458f01f20a5dfe509e84b2fd0ecc23f9",
    "short-contact-league": "53f123df1d74a87f842d4b0ce04154f5d67382794e22205ffde9c15b9a18283f",
    "short-contact-direct": "9a4a76c8ba750160ded5bd19db52b021c94a046244d621ea118782173dcb9812",
}
FAST_POLICIES = {
    "full-fast-sft": "1105bb0c49323a0aace6ed93cd2d4a18028b02464355233832d1d2efe25f318a",
    "full-fast-direct": "3b30e634a0ca24d4c15ddadb1e03d9491cb6d6a07fd670b54501a2b710f38add",
    "full-fast-league": "cbda14734b08d36a05b4ea2f0f83eddf819f55d706e72ce3ac85b965c9aefe30",
}
PLAYERS = {**POLICIES, **FIELD_POLICIES, **FAST_POLICIES}

PROBES = {
    "probe-supervised": "4291d06b0028bfce8ec7760f068b842fc110f21309da323b273e72e08009b832",
    "probe-direct": "dd064559dd9860f9d5ff190ecea4b3d7ed9a90195f12c3e929337a17aab4d6f2",
    "probe-league": "2aa1b239e5de5378c257fb8468e72603814685398aecca29d6da4f696ec4054d",
}


def probe_spec(name):
    key = name.removesuffix("-fixed")
    if key not in PROBES:
        raise ValueError("Expected a five-proposal player")
    file = resources.GEAR_LOOKUP.with_name(
        f"probe-geometry-{key.removeprefix('probe-')}.safetensors"
    )
    return file, PROBES[key]


def probe(name):
    from .probe_picker import Searcher

    path, pin = probe_spec(name)
    return Searcher.open(path, mode="geometry", sha256=pin)


def is_probe(name):
    return name.removesuffix("-fixed") in PROBES


FIELD_PATH = resources.DRIVE_PREVIEW.with_name("contact-fields.parquet")
FIELD_SHA = "79618ddd3a11b8aa98c13213be7364816af92f5650b1bb945bc65d0e8ad3a314"


def path(name):
    if name not in PLAYERS:
        raise ValueError("Choose a registered geometry, contact or motion policy")
    stage, method = name.split("-", 1)
    if name in POLICIES:
        method = "geometry-" + method
    return resources.GEAR_LOOKUP.with_name(f"turn-{stage}-{method}.safetensors")


def load(name):
    source = path(name)
    if name in FAST_POLICIES:
        from . import fast_command
        from .fast_picker import FastPicker

        return FastPicker.open(
            source, variant="fast", sha256=PLAYERS[name], estimates=fast_command.grid()
        )
    if name in FIELD_POLICIES:
        from .contact_fields import Fields
        from .field_picker import FieldPicker

        table = Fields.load(FIELD_PATH, sha256=FIELD_SHA)
        return FieldPicker.open(source, variant="contact", sha256=PLAYERS[name], fields=table)
    return CoordinatePicker.open(source, mode="geometry", sha256=PLAYERS[name])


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
        sha256=PLAYERS[name],
        ranked=[chosen(i) for i in indices],
    )


TESTERS = {
    "full-spatial-global": "62a42c75ad1cee3846c7ec10ae478d031b1c8285d75dc667ba28c115a6312cb1",
    "full-spatial-conditional": "a0d139e715b6cebcf2f46c2e753635be7ba05fb09918625ae55848e356d31387",
    "full-geometry-global": "95f81887201df475052a3006e54ea7c4d25ae1e3923ae5f834aea4d657c9ffe4",
    "full-geometry-conditional": "c7fd3567df83ba25d6f8d27403cbb0f514d4b32954c2a7679aaa8efcc08cb115",
    "short-spatial-global": "bc1e41a0b944aa1a4883dc1a27f9443aafc31c1537721454da4e5e8519426a60",
    "short-spatial-conditional": "276a50f70ce2621380a029e632c9d4688b6c9b56334d00fe80af378b7f55fb6d",
    "short-geometry-global": "ac3ab2e7863e6548405f8ebbe2d2abec0e2975d6655e999b773276f43dc3439d",
    "short-geometry-conditional": "efdeb5bed693cbf63acc536209859b58a27b06e4db978fedc8c90b80f56004b4",
}


def tester(name):
    """Choose an opponent by horizon, the designer it trained against, and its own inputs."""
    from .stress_policy import SIZES, StressPolicy

    if name not in TESTERS:
        raise ValueError("Choose a learned tester")
    stage, _, arm = name.split("-")
    path = resources.GEAR_LOOKUP.with_name(f"tester-{name}.safetensors")
    return StressPolicy.open(path, arm=arm, n=SIZES[stage], sha256=TESTERS[name])
