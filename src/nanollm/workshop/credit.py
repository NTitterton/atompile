"""Matched mechanical supervision. Only training decisions can supply a gradient mask."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, label_report, program, targets

from . import examples, study

CONFIG = game.ROOT / "configs/repair-credit.json"
PIN = "d25cf8107ca4c3bac6a9776133d2560712caa6586a04b4dd42c5cbd71ff0a3ce"
ROOT = Path("runs/repair-credit")
MASKS = Path("reports/repair-credit-masks.json.gz")
NAMES = ("random", "gain", "preference")


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed credit assignment plan")
    spec = json.loads(CONFIG.read_bytes())
    if (
        spec["study"] != study.PIN
        or spec["targets"] != targets.PIN
        or tuple(spec["evaluation"]["policies"]) != NAMES
        or spec["evaluation"]["sessions"] != study.settings()["evaluation"]["sessions"]
    ):
        raise ValueError("Mismatched repair studies")
    return spec


def sources():
    for name, stamp in settings()["inputs"].items():
        if digest(Path("reports") / f"{name}.json") != stamp:
            raise ValueError("Unexpected earlier training results")


def ids():
    return {
        f"{seed}.{arm}.{r:03}.{j}"
        for seed, arm in examples.units()
        if examples.split(seed) == "train"
        for r in range(game.settings()["training"]["rounds"])
        for j in range(len(game.openings()))
    }


def observations(root):
    for seed, arm in examples.units():
        if examples.split(seed) != "train":
            continue
        for _, _, trials, results in targets.replay(root, seed, arm):
            for item, z in zip(trials, results, strict=True):
                yield label_report.compare(item, z)


def match(rows, expected, seed):
    """Random membership uses only stratum totals and IDs within each stratum."""
    used = set()
    groups = defaultdict(list)
    successes = set()
    answers = {}
    for r in rows:
        key = r["id"]
        if key in used or key not in expected:
            raise ValueError("Repeated decision or wrong split")
        used.add(key)
        part, arm, _, _ = key.split(".")
        answer = program.Edit.parse(r["command"])
        if not all(math.isfinite(r[k]) for k in ("score", "parent_score")):
            raise ValueError("Invalid unshaped grade")
        if r["score"] > r["parent_score"]:
            successes.add(key)
        answers[key] = str(answer)
        groups[f"{part}.{arm}.{answer.fault}"].append(key)
    if used != expected:
        raise ValueError("Missing training decision")

    def rank(key):
        return hashlib.sha256(f"{seed}.{key}".encode("ascii")).digest(), key

    random = set()
    stats = {}
    for label, keys in sorted(groups.items()):
        good = successes.intersection(keys)
        sample = sorted(keys, key=rank)[: len(good)]
        random.update(sample)
        stats[label] = dict(
            examples=len(keys), kept=len(good), shared=len(good.intersection(sample))
        )
    return dict(
        rows=len(used),
        retained=len(successes),
        shared=len(random.intersection(successes)),
        commands=fingerprint(answers),
        strata=stats,
        random=sorted(random),
        gain=sorted(successes),
    )


def labels(rows):
    cfg = settings()["train"]
    data = match(rows, ids(), cfg["seed"])
    if data["rows"] != cfg["rows"] or any(len(data[k]) != cfg["keep"] for k in NAMES[:2]):
        raise ValueError("Changed target count")
    return dict(protocol=PIN, **data)
