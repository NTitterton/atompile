"""Data and training schedule for predicting eight joint signed load outcomes.

Read a closed list of historical sources and spring calculations. New force
reports are never inputs to this module, even after publication.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

from . import all_cuts as rank
from .fetch import digest

PIN = "c4ac78e2e6f4171b8dcc1005a708bdc19f505bee29eadb7e368ffb3ed526781d"
CFG = Path("configs/eight-signs.json")
PLAN = Path("reports/sign-examples.json")
TOKENS = Path("reports/sign-tokens.json")
FIT = Path("reports/sign-fit.json")
PRED = Path("reports/sign-predictions.json")
RAW = Path("reports/sign-readouts.json.gz")
REPORT = Path("reports/eight-signs.json")
LABELS = ("04+", "04-", "15+", "15-", "26+", "26-", "37+", "37-")
SOURCES = ("service-loads", "return-exchange", "trim-loads", "trim-exchange", "four-cuts")
COUNTS = (36, 21, 13, 7, 11)
N = sum(COUNTS)
FRESH = dict(one=5, two=35, three=77, four=79)
TEST = sum(FRESH.values())
SHIFTS = (0, 2, 4, 6)
STAGES = ("supervised", "fixed", "league")
SEEDS = (2731506, 2731507, 2731508)
GROUP = 16
TRAIN = N * len(SHIFTS)
SIZE = TEST * len(SHIFTS)
COLS = 8


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Different Eight Signs registration")
    cfg = json.loads(CFG.read_bytes())
    for name, sha in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != sha:
            raise ValueError("Changed sign source " + name)
    old = json.loads(Path("configs/shims.json").read_bytes())
    fit = old["fit"] | dict(
        supervised_epochs=6, game_epochs=4, seeds=list(SEEDS), designer_kl=0.05, tester_kl=0.025
    )
    if (
        cfg["version"] != "eight-signs-1"
        or tuple(cfg["studies"]) != SOURCES
        or tuple(cfg["training"]) != COUNTS
        or tuple(cfg["signs"]) != LABELS
        or cfg["n"] != N
        or cfg["test"] != TEST
        or cfg["labels"] != COLS
        or tuple(cfg["phases"]) != STAGES
        or cfg["adapter"] != old["adapter"]
        or cfg["optimizer"] != fit
        or fit["batch"] != GROUP
        or TRAIN % GROUP
        or SIZE % GROUP
    ):
        raise ValueError("Different model, inputs or schedule")
    return cfg


def order(seed, epoch, stage):
    if (
        seed not in SEEDS
        or stage not in ("teach", "game")
        or type(epoch) is not int
        or not 0 <= epoch < (6 if stage == "teach" else 4)
    ):
        raise ValueError("Different epoch or seed")
    order = list(range(TRAIN))
    random.Random(f"eight-signs-{seed}-{stage}-{epoch}").shuffle(order)
    return [order[i : i + GROUP] for i in range(0, TRAIN, GROUP)]


def sequence(shift):
    if type(shift) is not int or shift not in SHIFTS:
        raise ValueError("Expected a registered rotation of the queries")
    return tuple((shift + j) % COLS for j in range(COLS))


def read(name):
    if name not in (*SOURCES, "four-cuts-list", "all-cuts-ranks"):
        raise ValueError("Not an input to the prediction study")
    return json.loads((Path("reports") / (name + ".json")).read_bytes())


def outcome(detail):
    axis = detail["directions"]
    if set(axis) != set(LABELS):
        raise ValueError("Exactly eight signs required")
    observed = []
    for key in LABELS:
        entry = axis[key]
        status = entry["status"]
        valid = entry["valid"]
        back = entry["returns"]
        angle = entry["along_mdeg"]
        grade = entry["passed"]
        if any(type(x) is not bool for x in (valid, back, grade)) or status not in {
            "resolved",
            "stopped",
            "unresolved",
            "damaged",
        }:
            raise ValueError("Missing signed judgment")
        if (
            valid
            and (
                status != "resolved" or type(angle) not in (int, float) or not math.isfinite(angle)
            )
        ) or (grade != (valid and back and 20 <= angle <= 40)):
            raise ValueError("Wrong sign decision")
        observed.append(int(grade))
    if sum(observed) != detail["successes"] or all(observed) != detail["passed"]:
        raise ValueError("Disagreeing wheel verdict")
    return observed


def features(mass, level, angles):
    if (
        type(mass) is not int
        or not 100_000_000 <= mass < 150_000_000
        or type(level) is not int
        or level not in (875, 1070, 1265)
        or set(angles) != set(LABELS)
        or any(type(x) not in (int, float) or not 1 <= x < 100 for x in angles.values())
    ):
        raise ValueError("Expected masses in mDa, torques in pN nm and estimates in millidegrees")
    return dict(
        mass_mDa=mass, nominal_pN_nm=level, estimate_udeg=[round(angles[k] * 1000) for k in LABELS]
    )


def historical(study, doc):
    rows = []
    for name, r in sorted((doc["bodies"] if study in SOURCES[:2] else doc["results"]).items()):
        if study in SOURCES[:2]:
            levels = sorted(r["levels"].values(), key=lambda q: q["nominal_pN_nm"])
            if [q["nominal_pN_nm"] for q in levels] != [875, 1070, 1265]:
                raise ValueError("Missing historical torque")
        else:
            levels = [r]
        for q in levels:
            level = q["nominal_pN_nm"]
            mass = doc["mass_mDa"] if study == "return-exchange" else r["mass_mDa"]
            passed = outcome(q)
            estimates = {k: v["estimate_mdeg"] for k, v in q["directions"].items()}
            if any(
                v["load"] != (level if k[-1] == "+" else -level) for k, v in q["directions"].items()
            ):
                raise ValueError("Different sign or torque")
            rows.append(
                dict(
                    source=study, name=name, inputs=features(mass, level, estimates), targets=passed
                )
            )
    return rows


def prospective(panel, ranks, old):
    jobs = ranks["jobs"]
    names = {k for k, v in jobs.items() if v["nominated"]}
    if (
        len(names) != 11
        or names != set(old["drawings"])
        or len(jobs) != 207
        or len({v["carbon_sha256"] for v in jobs.values()}) != 207
    ):
        raise ValueError("Wrong training overlap")
    seen = set()
    cases = []
    for group, drawings in panel["drawings"].items():
        mass = rank.rule.GROUPS[group][-1]
        for r in drawings:
            if r["status"] != "eligible":
                continue
            name = rank.name(group, r["paths"])
            job = jobs[name]
            if (
                name in seen
                or r["k_A2"] is None
                or job["carbon_sha256"] != r["carbon_sha256"]
                or group != job["group"]
                or job["paths"] != r["paths"]
            ):
                raise ValueError("Mismatched spring input")
            seen.add(name)
            values = rank.score.estimates(panel["features"], r)
            estimates = {k: v["deflection_mdeg"] * 1070 / 1000 for k, v in values.items()}
            x = features(mass, 1070, estimates)
            if name in names:
                reference = old["results"][name]
                if (
                    job["carbon_sha256"] != old["drawings"][name]["carbon_sha256"]
                    or mass != reference["mass_mDa"]
                    or any(
                        reference["directions"][k]["estimate_mdeg"] != estimates[k] for k in LABELS
                    )
                ):
                    raise ValueError("Different forecast on a known wheel")
                continue
            cases.append(dict(name=name, group=group, carbon_sha256=job["carbon_sha256"], inputs=x))
    if set(jobs) != seen or Counter(v["group"] for v in cases) != FRESH:
        raise ValueError("Incomplete forecasting set")
    return sorted(cases, key=lambda v: v["name"])


def build():
    settings()
    sources = {k: read(k) for k in SOURCES}
    train = []
    for (s, doc), n in zip(sources.items(), COUNTS, strict=True):
        examples = historical(s, doc)
        if len(examples) != n:
            raise ValueError("Missing training examples")
        train.extend(examples)
    cases = prospective(read("four-cuts-list"), read("all-cuts-ranks"), sources["four-cuts"])
    masses = {r["inputs"]["mass_mDa"] for r in cases}
    # Older experiments have distinct masses. For the same-mass nominations,
    # use the actual set of deleted carbons as the exclusion key.
    if any(r["inputs"]["mass_mDa"] in masses and r["source"] != "four-cuts" for r in train):
        raise ValueError("Check for historical overlap by geometry")
    by_source = Counter()
    for row in train:
        by_source[row["source"]] += sum(row["targets"])
    return dict(
        version="sign-archive-1",
        protocol=PIN,
        reader=digest(Path(__file__)),
        labels=list(LABELS),
        positives=dict(by_source),
        training=train,
        evaluation=cases,
    )


def encode(d):
    return (json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def locked(pin):
    if PLAN.is_symlink() or not pin or digest(PLAN) != pin:
        raise ValueError("Unpinned sign examples")
    data = build()
    if encode(data) != PLAN.read_bytes():
        raise ValueError("Changed sign examples")
    return data
