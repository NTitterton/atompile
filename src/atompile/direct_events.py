"""Constrained responses to the published AtomBench questions. No grading inputs."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import event_prompts as e
from .fetch import digest

PIN = "515f532bc592b725bf29ebd7284c1a5116786908b16dda5744ba71a6c0ffecd9"
CONFIG = Path("configs/direct-events.json")
TOKENS = Path("reports/direct-prompts.json")
ARCHIVE = "6a83db33361cd6a832b8a03913442feeacf554d617316aef96ca29597583ccbc"
MODELS = ("gpt-oss", "inkling")
PHASES = ("supervised", "fixed", "league")
TORS = (0, 1000, 1040, 1045, 1050, 1055, 1060, 1065)
PROB = ("probabilities", "weights", "axes", "choice")
MICRO = 4
FINAL = 8
BUDGET = 131072
MULTIPLE = 64
LIMIT = 1024
SEED = 1728061


def settings():
    if CONFIG.is_symlink() or digest(CONFIG) != PIN:
        raise ValueError("Changed direct answer protocol")
    cfg = json.loads(CONFIG.read_bytes())
    if (
        cfg["questions"] != ARCHIVE
        or cfg["sources"]["reports/extension-questions.json"] != e.PIN
        or set(cfg["groups"]) != set(e.EVENTS)
        or len(e.EVENTS) != cfg["events"]
        or sum(t.count for t in e.EVENTS.values()) != cfg["prompts"]
        or tuple(cfg["models"]) != MODELS
        or tuple(cfg["players"]) != ("base", *PHASES)
        or tuple(cfg["torques"]) != TORS
        or cfg["seeds_per_role"] != 3
        or [
            cfg[k]
            for k in (
                "gpu_batch",
                "gpt_final",
                "token_budget",
                "width_multiple",
                "max_tokens",
                "engine_seed",
            )
        ]
        != [MICRO, FINAL, BUDGET, MULTIPLE, LIMIT, SEED]
    ):
        raise ValueError("Expected the nine public tasks")
    for filename, h in cfg["sources"].items():
        path = Path(filename)
        if path.is_symlink() or digest(path) != h:
            raise ValueError("Changed source " + filename)
    return cfg


def stamp(value):
    raw = json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


class Markers(NamedTuple):
    text: tuple[str, ...]
    options: tuple[str, ...]


def markers(split):
    field = e.definition(split).field

    def digits(count):
        return tuple(map(str, range(count)))

    if field == "move":
        return Markers(('{"move":',), digits(48))
    if field == "checks":
        return Markers(
            tuple((" " if i else "") + f"Move {i} start=" for i in range(48)), digits(128)
        )
    if field == "axes":
        return Markers(
            tuple((" " if i else "") + f"{k} diameter=" for i, k in enumerate("ABCD")), digits(4)
        )
    if field == "choice":
        return Markers(('{"choice":"',), tuple("ABCD"))
    if field == "probabilities":
        return Markers(
            tuple(("" if i else "Pass 1 or fail 0.") + f" Test {i}=" for i in range(8)), digits(2)
        )
    if field == "weights":
        return Markers(("Check one test from 0 through 7. Test=",), digits(8))
    if field == "torque_pN_nm":
        key = ", ".join(f"{k} for {x}" for k, x in zip("ABCDEFGH", TORS, strict=True))
        return Markers((key + ". Choice\n",), tuple("ABCDEFGH"))
    raise ValueError("Unknown request")


def starts(text):
    """The prompt itself supplies the legality mask, including marginal passes."""
    rows = re.findall(r"^([0-9]{2})  ([012]{8})$", text, re.MULTILINE)
    if [x for x, _ in rows] != [f"{i:02d}" for i in range(16)]:
        raise ValueError("Expected each opening in order")
    v = np.array([y != "0" for _, block in rows for y in block])
    if not v.any():
        raise ValueError("No legal start in question")
    return v


def shape(split, n):
    marks = markers(split)
    return (n, len(marks.text), len(marks.options))


def legal(split, rows):
    if split == "inspect_test":
        return np.stack([starts(q["prompt"]) for q in rows])
    return np.ones((len(rows), len(markers(split).options)), bool)


def players(cfg, split, model):
    e.definition(split)
    if model not in MODELS:
        raise ValueError("Unknown checkpoint")
    seed = cfg["groups"][split][2]
    if model == "inkling":
        return ("base",)
    return ("base", *(f"{k}-{i}" for k in PHASES for i in range(seed, seed + 3)))


def width(length):
    if type(length) is not int or not 0 < length <= LIMIT:
        raise ValueError("Oversize context")
    return (length + MULTIPLE - 1) // MULTIPLE * MULTIPLE


def blocks(n, w):
    if type(n) is not int or n <= 0 or width(w) != w:
        raise ValueError("Unexpected block size")
    cap = BUDGET // w // FINAL * FINAL
    return tuple((i, min(i + cap, n)) for i in range(0, n, cap))


def probabilities(z):
    values = z.astype(np.float64)
    raw = np.exp(values - values.max(-1, keepdims=True))
    return raw / raw.sum(-1, keepdims=True)


def validate(split, rows, v):
    mask = legal(split, rows)
    if v.dtype != np.float32 or v.shape != shape(split, len(rows)) or not np.isfinite(v).all():
        raise ValueError("Wrong score shape or nonfinite score")
    return mask


def decode(split, rows, v):
    mask = validate(split, rows, v)
    field = e.definition(split).field
    if field == "checks":
        return np.where(mask[:, None, :], v, -np.inf).argmax(-1)
    if field == "move":
        return v[:, 0].argmax(-1)
    if field == "torque_pN_nm":
        return np.array(TORS)[v[:, 0].argmax(-1)]
    if field == "probabilities":
        return probabilities(v)[:, :, 1]
    if field == "axes":
        return probabilities(v)
    if field in ("weights", "choice"):
        return probabilities(v[:, 0])
    raise ValueError("Unknown response")


def ensemble(split, three):
    x, y, z = three
    if x.shape != y.shape or x.shape != z.shape or not all(np.isfinite(q).all() for q in three):
        raise ValueError("Mismatched seed tables")
    if e.definition(split).field in PROB:
        return ((x + y) + z) / 3.0
    return np.where(y == z, y, x)


def lines(split, rows, values):
    t = e.definition(split)
    if len(rows) != t.count or e.files.digest(e.transfer.lines(rows)) != t.sha256:
        raise ValueError("Different question order")
    return e.transfer.lines(
        dict(id=q["id"], **{t.field: v.tolist()}) for q, v in zip(rows, values, strict=True)
    )
