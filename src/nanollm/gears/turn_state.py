"""A compact portable observation for a single request, with no direct cycle outcomes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import load, save

from atompile import grade
from nanollm.posttrain.moving_arena import REQUESTS

from . import contact_fields, turn_head
from . import turn_arrays as ta
from .coordinate_inputs import parse

VERSION = "atompile-turn-state-v1"
MAX_BYTES = 32768


@dataclass(frozen=True)
class Observation:
    row: dict
    values: dict
    sha256: str


def metadata(prompt, details):
    from .turn_live import request

    if (
        not isinstance(prompt, str)
        or not isinstance(details, str)
        or max(len(prompt), len(details)) > 4096
    ):
        raise ValueError("Expected one printed prompt and its placement brief")
    brief = request(details)
    q = parse(prompt)
    if (
        q.mesh != brief.mesh
        or q.load != brief.load
        or q.pitch != brief.pitch
        or q.support != brief.support
        or REQUESTS[brief.goal] != q.goal
        or not np.array_equal(
            np.stack(np.unravel_index(contact_fields.index(q), contact_fields.SHAPE)[1:], axis=-1),
            brief.points,
        )
    ):
        raise ValueError("Printed request does not match the setup")
    return dict(
        format=VERSION,
        revision=turn_head.REVISION,
        menu=turn_head.MAPPING,
        row=dict(id=ta.fingerprint(prompt), prompt=prompt, details=details, mesh=brief.mesh),
    )


def seal(fields):
    return ta.fingerprint(
        json.dumps({k: ta.array_key(v) for k, v in fields.items()}, sort_keys=True)
    )


def checked(doc, data, sha):
    if (
        not isinstance(doc, dict)
        or not isinstance(row := doc.get("row"), dict)
        or doc != metadata(row.get("prompt"), row.get("details"))
    ):
        raise ValueError("Unknown placement prompt, tokenizer or revision")
    ids = [row["id"]]
    table = ta.pack("states", ids, **data)
    values = ta.unpack("states", table, ids)
    return Observation(row, values, sha)


def read(path, *, sha256=None):
    raw, sha = turn_head.checked(path, MAX_BYTES, sha256)
    try:
        fields = load(raw)
        code = fields.pop("binding")
        if code.dtype != np.uint8 or code.shape != (32,) or code.tobytes().hex() != seal(fields):
            raise ValueError("Different observation tensors or question")
        labels = fields.pop("metadata")
        if labels.dtype != np.uint8 or labels.ndim != 1:
            raise ValueError("Expected a single request record")
        return checked(grade._load(labels.tobytes()), fields, sha)
    except (KeyError, TypeError, SafetensorError, RecursionError) as exc:
        raise ValueError("Incomplete or malformed observation") from exc


def write(path, prompt, details, data):
    doc = metadata(prompt, details)
    checked(doc, data, None)
    labels = json.dumps(doc, ensure_ascii=False, sort_keys=True).encode()
    fields = dict(data, metadata=np.frombuffer(labels, dtype=np.uint8))
    fields["binding"] = np.frombuffer(bytes.fromhex(seal(fields)), dtype=np.uint8)
    raw = save(fields)
    if len(raw) > MAX_BYTES:
        raise ValueError("Oversize observation")
    dest = Path(path)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("xb") as f:
        f.write(raw)
    return read(dest, sha256=hashlib.sha256(raw).hexdigest())


def export(path, index):
    """Exercise the format with a real archived GPT-OSS observation, without Torch."""
    from .turn_exam import questions

    if type(index) is not int or not 1 <= index <= ta.SIZES["test"]:
        raise ValueError("Choose a request number from 1 to 960")
    rows = questions()
    q = rows[index - 1]
    values = {k: v[index - 1 : index].copy() for k, v in turn_head.states_for(rows).items()}
    return write(path, q["prompt"], q["details"], values)
