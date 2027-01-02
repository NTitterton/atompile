"""Independent choice scores on the exact Shuffled Cuts panels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import shuffled_cuts as original
from .fetch import digest

d, p, task = original.d, original.p, original.task
PIN = "2f43180844b4af89b25c6455109e2e01b6c1b2abab5f24e54bb3ab4880205f19"
CFG = Path("configs/separate-cuts.json")
TOKENS = Path("reports/separate-tokens.json")
PROBE = Path("reports/separate-probe.json")
FIT = Path("reports/separate-fit.json")
PRED = Path("reports/separate-choices.json")
RAW = d.archive(PRED)
RESULT = Path("reports/separate-scores.json")
VIEWS = (*original.VIEWS, "reversed")
M, SCALE = original.M, original.SCALE
PLAN = original.PLAN
GEARS, HISTORY = original.GEARS, original.HISTORY
validate, render, table, fresh = original.validate, original.render, original.table, original.fresh
LAYOUT = dict(
    prefix=p.BASE,
    markers=p.COLS,
    length=p.STRIDE,
    padding=p.WIDTH - p.USED,
    width=p.WIDTH,
    query=p.BASE + p.STRIDE - 1,
    layers=36,
    microbatch=p.MICRO,
    batch=p.GROUP,
)


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed attention specification")
    doc = json.loads(CFG.read_bytes())
    if (
        doc["version"] != "separate-cuts-1"
        or doc["model"] != p.MODEL
        or doc["revision"] != p.REVISION
        or doc["layout"] != LAYOUT
        or tuple(doc["presentations"]) != VIEWS
        or tuple(doc["players"]) != p.ROLES
        or tuple(doc["seeds"]) != p.SEEDS
        or tuple(doc["phases"]) != p.STAGES
        or tuple(doc["fit"]["epochs"]) != p.BATCHES
        or doc["primary"]["questions"] != M
        or doc["primary"]["divisor"] != M * SCALE
        or doc["primary"]["seed"] != 270102601
        or any(
            Path(k).is_symlink() or not Path(k).is_file() or digest(Path(k)) != v
            for k, v in doc["sources"].items()
        )
    ):
        raise ValueError("Different cases, grouping, protocol, training or model")
    original.settings()
    return doc


def orders(split, view):
    if view != "reversed":
        return original.orders(split, view)
    if split != "test":
        raise ValueError("Intact reversal is held out")
    return tuple((a[::-1], b[::-1]) for a, b in original.orders(split, "shuffled"))


def indices(split, view):
    return np.asarray([validate(row) for row in orders(split, view)], dtype=np.int64)


def layout():
    """Logical positions, branch identities, and the sixteen physical readouts."""
    positions = (
        list(range(p.BASE))
        + list(range(p.BASE, p.BASE + p.STRIDE)) * p.COLS
        + [0] * (p.WIDTH - p.USED)
    )
    # Negative branch IDs are used for padding. Zero indicates the question.
    branches = (
        [0] * p.BASE
        + [i + 1 for i in range(p.COLS) for _ in range(p.STRIDE)]
        + [-1] * (p.WIDTH - p.USED)
    )
    targets = list(range(p.BASE + p.STRIDE - 1, p.USED, p.STRIDE))
    return dict(positions=positions, branches=branches, targets=targets)


def validate_tokens(doc):
    cfg = settings()["sources"]
    old = d.read(original.TOKENS, cfg[str(original.TOKENS)])
    if (
        doc["version"] != "separate-tokens-1"
        or doc["layout"] != layout()
        or doc["protocol"] != PIN
        or doc["original"] != cfg[str(original.TOKENS)]
        or doc["plan"] != cfg[str(PLAN)]
        or any(doc[k] != old[k] for k in ("training", "payoffs", "tokenizer"))
        or doc["groups"]["train"] != old["groups"]["train"]
        or not doc["source"]
        or not all(d.fingerprint(v) for v in doc["source"].values())
        or set(doc["groups"]) != {"train", "test"}
        or set(doc["groups"]["test"]) != set(map(str, range(8)))
        or (doc["rows"], doc["tokens"], doc["markers"]) != (3840, 1443840, 61440)
    ):
        raise ValueError("Changed attention data or settings")
    panel = doc["groups"]["test"]
    old_test = old["groups"]["test"]
    if any(panel[k] != v for k, v in old_test.items()):
        raise ValueError("Earlier questions changed")
    for i in (0, 1):
        entry = panel[str(6 + i)]
        previous = old_test[str(2 + i)]
        if (
            entry["view"] != "reversed"
            or entry["index"] != 6 + i
            or entry["maps"] != d.stamp(orders("test", "reversed")[p.sections("test")[i]])
            or any(
                v != previous[k]
                for k, v in entry.items()
                if k not in ("tokens", "index", "view", "maps")
            )
            or entry.keys() != previous.keys()
            or entry["tokens"].keys() != previous["tokens"].keys()
            or any(
                (v == previous["tokens"][k]) == (k in ("inputs", "prompts"))
                for k, v in entry["tokens"].items()
            )
            or not all(d.fingerprint(entry["tokens"][k]) for k in ("inputs", "prompts"))
        ):
            raise ValueError("Invalid reversal")
    if (
        len({entry["tokens"]["inputs"] for q in doc["groups"].values() for entry in q.values()})
        != 13
    ):
        raise ValueError("Expected disjoint input groups")


def token_report(pin):
    doc = d.read(TOKENS, pin)
    validate_tokens(doc)
    return doc


def differences(left, right):
    a, b = (np.asarray(v, dtype=np.float64) for v in (left, right))
    if not a.size or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Need finite matching arrays")
    diff = np.abs(a - b)
    return dict(
        scores=a.size,
        changed=int(np.count_nonzero(diff)),
        maximum=float(diff.max()),
        mean=float(diff.mean()),
    )


def compare(raw):
    pairs, independent = map(lambda x: np.array(x, dtype=np.float64), (raw["packed"], raw["alone"]))
    if (
        pairs.shape != (16, 16, 2)
        or independent.shape != (16, 2)
        or set(raw) != {"packed", "alone"}
    ):
        raise ValueError(
            "Expected 8 practice examples, their reversals and 16 separate continuations"
        )
    return dict(
        reversed=differences(pairs[:8], pairs[8:, ::-1]), alone=differences(pairs[0], independent)
    )


def validate_probe(doc, token, pin):
    if (
        doc["version"] != "separate-probe-1"
        or doc["protocol"] != PIN
        or doc["tokens"] != pin
        or doc["source"] != token["source"]
        or doc["drawing_group"] != token["groups"]["train"]["0"]["tokens"]["inputs"]
        or doc["training_indices"] != list(range(8))
        or doc["comparison"] != compare(doc["raw"])
        or set(doc["prefixes"]) != {"packed", "alone"}
        or not all(d.fingerprint(v) for v in doc["prefixes"].values())
        or doc["revision"] != p.REVISION
    ):
        raise ValueError("Unexpected check on practice questions")
