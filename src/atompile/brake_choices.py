"""Rebuild five-brake responses, including the single precommitted machine proposal."""

from __future__ import annotations

import base64
import hashlib
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path

import numpy as np
from safetensors.numpy import save

from . import brake_review as score
from . import brake_tasks as tasks
from .fetch import digest

p, d = tasks.p, tasks.d
ROLES = p.ROLES
MODELS = tuple((r, stage, seed) for seed in p.SEEDS for stage in p.STAGES for r in ROLES)
ALL = tuple((split, i) for split in d.PANELS for i in range(len(p.PARTS[split])))
TEST = tuple((k, j) for k, j in ALL if k != "train")
COUNT = len(p.names()) * 2 * p.COLS
PREDICTIONS = COUNT * (p.TEST + p.REPEAT)
TRAINING = COUNT * p.TRAIN
LIMIT = 11_000_000


def source():
    files = (p, d, tasks, score)
    return {
        **{m.__name__: digest(Path(m.__file__)) for m in files},
        __name__: digest(Path(__file__)),
    }


def experiment(plan, fit):
    board, drafts, _ = tasks.locked(plan)
    training = d.read(p.FIT, fit)
    cfg = training["plan"]
    prompts = d.read(p.TOKENS, cfg["prompts"])
    if (
        training["version"] != "brake-fit-1"
        or training["steps"] != 5040
        or training["adapters"] != 18
        or training["rows"] != 80640
        or not 0 <= training["error"] <= 2e-10
        or not 0 <= training["gradient_error"] <= 2e-9
        or cfg["protocol"] != p.PIN
        or cfg["inputs"] != plan
        or cfg["roles"] != list(p.ROLES)
        or cfg["phases"] != list(p.STAGES)
        or cfg["design"] != board["design"]
        or cfg["training"] != board["training"]
        or cfg["optimizer"] != p.hyperparameters(p.settings())
        or prompts["protocol"] != p.PIN
        or prompts["design"] != cfg["design"]
        or prompts["tokenizer"] != cfg["tokenizer"]
        or any(
            v != training["run"]["parts"][i]["plan"] for i, v in prompts["groups"]["train"].items()
        )
    ):
        raise ValueError("Changed fit or contexts")
    return board, drafts, training, prompts


def key(split, j):
    if type(j) is not int or (split, j) not in ALL:
        raise ValueError("Unregistered group")
    return f"{split}-{j}"


def sequence(reverse):
    if type(reverse) is not bool:
        raise ValueError("Expected a Boolean traversal direction")
    return TEST[::-1] if reverse else ALL


def pack(values, split, j):
    key(split, j)
    if set(values) != set(p.names()):
        raise ValueError("Missing a trained player or base")
    n = p.PARTS[split][j]
    out = {}
    for name, a in values.items():
        if (
            a.dtype != np.float32
            or a.shape != (n, 2 * p.COLS)
            or not np.isfinite(a).all()
            or np.max(np.abs(a)) > 1e4
        ):
            raise ValueError("Expected binary digit scores for every marker")
        out[name] = base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")
    return out


def unpack(archive, split):
    if split not in p.PARTS or set(archive) != {key(*part) for part in ALL}:
        raise ValueError("Missing or extra archive groups")
    groups = []
    for j, n in enumerate(p.PARTS[split]):
        raw = archive[key(split, j)]
        values = {}
        if set(raw) != set(p.names()):
            raise ValueError("Incomplete score group")
        for name, z in raw.items():
            if type(z) is not str or len(z) != (n * 2 * p.COLS * 4 + 2) // 3 * 4:
                raise ValueError("Invalid score length")
            values[name] = np.frombuffer(base64.b64decode(z, validate=True), "<f4").reshape(
                n, 2 * p.COLS
            )
        if pack(values, split, j) != raw:
            raise ValueError("Noncanonical scores")
        groups.append(values)
    return {k: np.concatenate([v[k] for v in groups]) for k in p.names()}


def tensor_hash(key, a):
    return hashlib.sha256(save({key: np.ascontiguousarray(a, dtype=np.float32)})).hexdigest()


def check_training(training, forward):
    """Concatenate all score groups and rebuild the fitting tensors, including the base."""
    if set(forward) != set(p.names()):
        raise ValueError("Missing historical logits")
    job = training["run"]
    neutral = np.tile(forward["base"], (1, 2))
    if tensor_hash("base", neutral) != job["job"]["neutral"]:
        raise ValueError("Base scores differ from final training evaluation")
    results = {}
    for seed in p.SEEDS:
        for stage in p.STAGES:
            z = np.hstack([forward[f"{r}-{stage}-{seed}"] for r in ROLES])
            expected = job["seeds"][str(seed)][stage]["result"]
            if tensor_hash("pair", z) != expected:
                raise ValueError("Adapter scores differ from final training evaluation")
            results[f"{stage}-{seed}"] = expected
    return results


def validate_runs(job, runs, archive, prompts, training):
    if len(runs) != 2 or set(archive) != {key(*part) for part in ALL}:
        raise ValueError("A fit check and both evaluation runs are required")
    peers = {}
    for reverse in (False, True):
        for (split, j), note in zip(sequence(reverse), runs[int(reverse)], strict=True):
            name = key(split, j)
            prefix = note["prefix"]
            first = peers.setdefault(name, note)
            if (
                note["part"] != j
                or note["case"] != split
                or note["order"] != list(p.names(reverse))
                or note["job"] != job
                or note["scores"] != d.stamp(archive[name])
                or prefix["plan"] != prompts["groups"][split][str(j)]
                or note["tensor"] != first["tensor"]
                or not d.fingerprint(note["tensor"])
                or prefix["sha256"] != first["prefix"]["sha256"]
                or not d.fingerprint(prefix["sha256"])
                or split == "train"
                and prefix["sha256"] != training["run"]["job"]["activation"][str(j)]
            ):
                raise ValueError("Different traversals, inputs, scores or groups")
    return check_training(training, unpack(archive, "train"))


def probabilities(z, neutral):
    """Exact binary32 inputs. Return decimal softmax values before rounding."""
    if len(z) != 32 or neutral is not None and len(neutral) != 32:
        raise ValueError("Incomplete digit pairs")
    margins = []
    for i in range(0, 32, 2):
        value = Decimal.from_float(float(z[i + 1])) - Decimal.from_float(float(z[i]))
        if neutral is not None:
            value -= Decimal.from_float(float(neutral[i + 1])) - Decimal.from_float(
                float(neutral[i])
            )
        margins.append(value)
    high = max(margins)
    weights = [(x - high).exp() for x in margins]
    total = sum(weights)
    return [v / total for v in weights]


def rounded(probs):
    return [round(v * p.SCALE) for v in probs]


def forecasts(values):
    """Each ensemble averages its three unrounded policies separately."""
    n = len(values["base"])
    if (
        set(values) != set(p.names())
        or not n
        or any(
            a.shape != (n, 32)
            or a.dtype != np.float32
            or not np.isfinite(a).all()
            or np.max(np.abs(a)) > 1e4
            for a in values.values()
        )
    ):
        raise ValueError("Wrong player or row counts")
    labels = (*p.STAGES, *(f"{stage}-{seed}" for stage in p.STAGES for seed in p.SEEDS))
    roles = {r: {k: [] for k in labels} for r in ROLES}
    roles["designer"]["base"] = []
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.rounding = ROUND_HALF_EVEN
        for i, base in enumerate(values["base"]):
            roles["designer"]["base"].append(rounded(probabilities(base, None)))
            for role, players in roles.items():
                for stage in p.STAGES:
                    group = []
                    for seed in p.SEEDS:
                        name = f"{stage}-{seed}"
                        row = probabilities(values[f"{role}-{name}"][i], base)
                        players[name].append(rounded(row))
                        group.append(row)
                    players[stage].append(
                        rounded([sum(z) / len(group) for z in zip(*group, strict=True)])
                    )
    return roles


def winner(row):
    if (
        len(row) != 16
        or any(type(v) is not int or not 0 <= v <= p.SCALE for v in row)
        or abs(sum(row) - p.SCALE) > 8
    ):
        raise ValueError("Expected sixteen rounded probabilities")
    return row.index(max(row))


def nominate(drafts, policy):
    if len(drafts) != p.REPEAT or len(policy) != p.REPEAT:
        raise ValueError("Use all repeating questions")
    d.names(drafts, "repeat")
    entries = []
    for i, (draft, row) in enumerate(zip(drafts, policy, strict=True)):
        j = winner(row)
        if j:
            entries.append((-row[j], d.complete(draft, d.ACTIONS[j]), i, d.ACTIONS[j]))
    if not entries:
        return dict(word=d.REFERENCE, question=None, code="00", probability=None, opportunities=0)
    value, w, i, code = min(entries)
    return dict(word=w, question=i, code=code, probability=-value, opportunities=len(entries))


def choose(drafts, board, archive):
    forecasts_by_split = {}
    votes = {}
    challenges = {}
    for split in ("test", "repeat"):
        forecast = forecasts(unpack(archive, split))
        forecasts_by_split[split] = forecast
        decisions = {
            k: [d.ACTIONS[winner(row)] for row in v] for k, v in forecast["designer"].items()
        }
        controls = tasks.controls(drafts[split], board["model"])
        if controls != board["controls"][split] or controls.keys() & decisions.keys():
            raise ValueError("Changed training-only rules")
        votes[split] = decisions | controls
        challenges[split] = {
            k: [winner(row) for row in v] for k, v in forecast["inspector"].items()
        }
    selected = nominate(drafts["repeat"], forecasts_by_split["repeat"]["designer"]["league"])
    return dict(
        votes=votes,
        challenges=challenges,
        probabilities=forecasts_by_split,
        scale=p.SCALE,
        selected=selected,
    )


def receipt(job, board, drafts, training, prompts, raw, parts, pin):
    if (
        job["protocol"] != p.PIN
        or training["plan"]["inputs"] != job["plan"]
        or digest(p.FIT) != job["fit"]
        or not d.fingerprint(pin)
    ):
        raise ValueError("Unexpected fit or protocol")
    history = validate_runs(job, parts, raw, prompts, training)
    return dict(
        version=p.VERSION,
        protocol=p.PIN,
        design=board["design"],
        training=board["training"],
        job=job,
        archive=pin,
        reader=source(),
        runs=parts,
        historical=history,
        checked=TRAINING,
        scores=PREDICTIONS,
        **choose(drafts, board, raw),
    )


def verify(plan, picks):
    doc = d.read(p.PRED, picks, p.LIMIT)
    job = doc["job"]
    if job["plan"] != plan:
        raise ValueError("Different training matrix")
    board, drafts, training, prompts = experiment(plan, job["fit"])
    raw = d.read(p.RAW, doc["archive"], LIMIT, packed=True)
    checked = receipt(job, board, drafts, training, prompts, raw, doc["runs"], doc["archive"])
    if d.encode(checked) != d.encode(doc):
        raise ValueError("Votes, controls or probabilities differ")
    return doc, drafts
