"""Recover every signed prediction from the model readouts without force results."""

from __future__ import annotations

import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import sign_review as game
from .fetch import digest

p, rules = game.p, game.rules
ROLES = ("forecast", "inspector")
MODELS = tuple((role, phase, seed) for role in ROLES for phase in p.STAGES for seed in p.SEEDS)
GROUPS = (0, 1)
CONTEXTS = (384, 400)
TOTAL = p.SIZE * (1 + len(MODELS)) * p.COLS * 2
LIMIT = 1_500_000


def source():
    return {
        p.__name__: digest(Path(p.__file__)),
        rules.__name__: digest(Path(rules.__file__)),
        game.__name__: digest(Path(game.__file__)),
        __name__: digest(Path(__file__)),
    }


def stamp(data):
    return sha256(p.encode(data)).hexdigest()


def order(reverse):
    keys = ["base", *(f"{r}-{f}-{s}" for r, f, s in MODELS)]
    return list(reversed(keys)) if reverse else keys


def experiment(plan, fit):
    board = p.locked(plan)
    if not fit or p.FIT.is_symlink() or digest(p.FIT) != fit:
        raise ValueError("Use the audited fit")
    training = json.loads(p.FIT.read_bytes())
    cfg = training["plan"]
    if p.TOKENS.is_symlink() or digest(p.TOKENS) != cfg["prompts"]:
        raise ValueError("Different token receipt")
    prompts = json.loads(p.TOKENS.read_bytes())
    if (
        training["version"] != "sign-fit-1"
        or training["steps"] != 924
        or training["adapters"] != 18
        or training["rows"] != 14784
        or training["error"] > 2e-10
        or training["gradient_error"] > 2e-9
        or cfg["protocol"] != p.PIN
        or cfg["inputs"] != plan
        or cfg["roles"] != list(ROLES)
        or cfg["phases"] != list(p.STAGES)
        or prompts["protocol"] != p.PIN
        or prompts["board"] != plan
        or prompts["groups"]["train"]["0"] != training["run"]["parts"]["0"]["plan"]
    ):
        raise ValueError("Different training receipt")
    return board, training, prompts


def pack(values, part):
    if type(part) is not int or part not in GROUPS or set(values) != set(order(False)):
        raise ValueError("Unknown adapter or group")
    n = CONTEXTS[part]
    out = {}
    for key, a in values.items():
        if a.dtype != np.float32 or a.shape != (n, 2 * p.COLS) or not np.isfinite(a).all():
            raise ValueError("Expected binary readouts")
        out[key] = base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")
    return out


def unpack(raw):
    if set(raw) != {str(j) for j in GROUPS}:
        raise ValueError("Need all score groups")
    groups = []
    for j in GROUPS:
        values = {}
        n = CONTEXTS[j]
        for name, z in raw[str(j)].items():
            if not isinstance(z, str) or len(z) > 40000:
                raise ValueError("Invalid encoded scores")
            values[name] = np.frombuffer(base64.b64decode(z, validate=True), dtype="<f4").reshape(
                n, p.COLS * 2
            )
        if pack(values, j) != raw[str(j)]:
            raise ValueError("Noncanonical scores")
        groups.append(values)
    return {k: np.concatenate([part[k] for part in groups]) for k in order(False)}


def read_archive(pin):
    if p.RAW.is_symlink() or p.RAW.stat().st_size > LIMIT or digest(p.RAW) != pin:
        raise ValueError("Wrong score archive")
    with gzip.open(p.RAW, "rb") as stream:
        body = stream.read(LIMIT + 1)
    if len(body) > LIMIT:
        raise ValueError("Oversized archive")
    obj = json.loads(body)
    if p.encode(obj) != body:
        raise ValueError("Noncanonical archive")
    return obj


def validate_runs(job, runs, archive, prompts):
    if len(runs) != 2 or set(archive) != {"0", "1"}:
        raise ValueError("Two traversals required")
    for rev in range(2):
        group = runs[rev]
        indices = GROUPS[::-1] if rev else GROUPS
        for j, note in zip(indices, group, strict=True):
            peer = runs[0][j]
            prefix = note["prefix"]
            if (
                note["part"] != j
                or note["case"] != "test"
                or note["order"] != order(rev)
                or note["job"] != job
                or note["scores"] != stamp(archive[str(j)])
                or prefix["plan"] != prompts["groups"]["test"][str(j)]
                or note["tensor"] != peer["tensor"]
                or prefix["sha256"] != peer["prefix"]["sha256"]
                or len(prefix["sha256"]) != 64
            ):
                raise ValueError("Different traversals, contexts or scores")


def forecasts(board, raw):
    cases = board["evaluation"]
    if len(cases) != p.TEST or any("targets" in x for x in cases):
        raise ValueError("Only ungraded cases allowed")
    z = unpack(raw)
    coef, rate = rules.fit(board["training"])
    known = rules.predict(cases, coef, rate)
    m = rules.views(cases)
    b = z["base"]
    base = np.concatenate((b, b), axis=1)
    native = game.split(base)[0]
    fore = {"base": rules.physical(rules.bernoulli(native))}
    inspectors = {}
    for phase in p.STAGES:
        for seed in p.SEEDS:
            k = f"{phase}-{seed}"
            pair = np.concatenate([z[f"{r}-{k}"] for r in ROLES], axis=1)
            f, i = game.policies(pair, base, m)
            fore[k] = rules.physical(rules.bernoulli(f))
            inspectors[k] = rules.physical(np.exp(i))
        for obj in (fore, inspectors):
            obj[phase] = np.mean([obj[f"{phase}-{s}"] for s in p.SEEDS], axis=0)

    def collapse(obj):
        return {k: v.mean(1) for k, v in obj.items()}

    predictions = known | collapse(fore)
    probes = collapse(inspectors)
    if any(
        x.shape != (p.TEST, p.COLS) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1
        for x in (*predictions.values(), *probes.values())
    ) or any(abs(x.sum(1) - 1).max() > 1e-12 for x in probes.values()):
        raise ValueError("Invalid probabilities")
    return predictions, probes, fore, inspectors, coef


def summary(board, raw):
    pred, probe, fore, inspect, coef = forecasts(board, raw)

    def encode(scores):
        return {k: v.round(11).tolist() for k, v in scores.items()}

    def spread(scores):
        return {k: float(np.ptp(v, axis=1).mean().round(11)) for k, v in scores.items()}

    return dict(
        names=[r["name"] for r in board["evaluation"]],
        signs=list(p.LABELS),
        coefficients=coef.round(10).tolist(),
        probabilities=encode(pred),
        inspection=encode(probe),
        mean_range=spread(fore),
        mean_inspection_range=spread(inspect),
    )


def verify(plan, pin):
    if not pin or p.PRED.is_symlink() or digest(p.PRED) != pin:
        raise ValueError("Pin the predictions")
    doc = json.loads(p.PRED.read_bytes())
    job = doc["job"]
    if (
        doc["version"] != "sign-choices-1"
        or job["plan"] != plan
        or job["protocol"] != p.PIN
        or doc["reader"] != source()
        or doc["scores"] != TOTAL
    ):
        raise ValueError("Different score reader or experiment")
    board, _, prompts = experiment(plan, job["training"])
    raw = read_archive(doc["archive"])
    validate_runs(job, doc["runs"], raw, prompts)
    if summary(board, raw) != doc["decisions"]:
        raise ValueError("Changed sign forecasts")
    return board, raw
