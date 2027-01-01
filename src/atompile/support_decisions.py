"""Reproduce every menu choice without opening the solved test designs."""

from __future__ import annotations

import base64
import gzip
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import support_policy as game
from .fetch import digest

p = game.p
ROLES = p.ROLES
MODELS = tuple((role, phase, seed) for role in ROLES for phase in p.STAGES for seed in p.SEEDS)
PLAYERS = tuple(
    name for phase in p.STAGES for name in (phase, *(f"{phase}-{seed}" for seed in p.SEEDS))
)
DESIGN = ("gain", "train-mean", "ridge", "native", *PLAYERS)
CHALLENGE = ("mode", "ridge", "native", *PLAYERS)
PER = 384
LIMIT = 2_000_000
stamp = p.stamp


def source():
    modules = (p, game, p.inventory)
    return {
        **{m.__name__: digest(Path(m.__file__)) for m in modules},
        __name__: digest(Path(__file__)),
    }


def sizes(n):
    if type(n) is not int or not 4 <= n <= 2 * p.CAPS["test"] or n % 4:
        raise ValueError("Expected complete test batches")
    return tuple(min(PER, 4 * n - i) for i in range(0, 4 * n, PER))


def total(board):
    return sum(sizes(len(board["test"]))) * len(order(False)) * game.COLS


def order(reverse):
    keys = ["base", *(f"{r}-{f}-{s}" for r, f, s in MODELS)]
    return list(reversed(keys)) if reverse else keys


def experiment(plan, fit):
    training = p.inventory.read(p.FIT, fit, p.LIMIT)
    cfg = training["plan"]
    prompts = p.inventory.read(p.TOKENS, cfg["prompts"], p.LIMIT)
    q, t = p.locked(plan, cfg["training"])
    n = 4 * len(q["panels"]["train"])
    if (
        training["version"] != "support-fit-1"
        or training["steps"] != 36 * n // p.BATCH
        or training["rows"] != 36 * n
        or training["adapters"] != 18
        or not 0 <= training["error"] <= 2e-10
        or not 0 <= training["gradient_error"] <= 2e-9
        or cfg["protocol"] != p.PIN
        or cfg["inputs"] != plan
        or cfg["metrics"] != list(game.LOSS)
        or cfg["roles"] != list(ROLES)
        or cfg["phases"] != list(p.STAGES)
        or cfg["contexts"] != n
        or cfg["examples"] != n // 4
        or prompts["protocol"] != p.PIN
        or prompts["questions"] != plan
        or prompts["training"] != cfg["training"]
        or prompts["groups"]["train"] != {k: v["plan"] for k, v in training["run"]["parts"].items()}
    ):
        raise ValueError("Different training receipt")
    board = {**q["panels"], "labels": t["training"]}
    group = prompts["groups"]["test"]
    if tuple(group[str(j)]["tokens"]["rows"] for j in range(len(group))) != sizes(
        len(board["test"])
    ):
        raise ValueError("Different test groups")
    return board, training, prompts


def pack(values, n):
    if type(n) is not int or n % p.BATCH or not 0 < n <= PER or set(values) != set(order(False)):
        raise ValueError("Missing model or wrong part size")
    out = {}
    for name, a in values.items():
        if a.dtype != np.float32 or a.shape != (n, game.COLS) or not np.isfinite(a).all():
            raise ValueError("Expected full GPT-OSS readouts")
        out[name] = base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")
    return out


def unpack(raw, count):
    shape = sizes(count)
    if set(raw) != {str(i) for i in range(len(shape))}:
        raise ValueError("Missing group")
    groups = []
    for i, n in enumerate(shape):
        group = {}
        for k, z in raw[str(i)].items():
            if not isinstance(z, str) or len(z) > 41000:
                raise ValueError("Unknown readout format")
            group[k] = np.frombuffer(base64.b64decode(z, validate=True), dtype="<f4").reshape(
                n, game.COLS
            )
        if pack(group, n) != raw[str(i)]:
            raise ValueError("Different score encoding")
        groups.append(group)
    return {k: np.concatenate([g[k] for g in groups]) for k in order(False)}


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
    ids = tuple(range(len(prompts["groups"]["test"])))
    if len(runs) != 2 or not ids or set(archive) != {str(k) for k in ids}:
        raise ValueError("Two traversals required")
    for rev in range(2):
        group = runs[rev]
        indices = ids[::-1] if rev else ids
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


def pick(row, v):
    if len(v) != 4 or not np.isfinite(v).all():
        raise ValueError("Expected four finite scores")
    return min(zip(row["menu"], v, strict=True), key=lambda z: (-round(float(z[1]), 11), z[0]))[0]


def choices(test, v):
    return [pick(r, x) for r, x in zip(test, v, strict=True)]


def axes(v):
    if v.shape[1:] != (4, 4) or not np.isfinite(v).all():
        raise ValueError("Expected four directions per repair")
    return [[max(p.SHIFTS, key=lambda i: round(float(a[i]), 11)) for a in menu] for menu in v]


def probabilities(test, raw):
    """The raw answer letters rotate with the menu. The direction digits do not."""
    z = unpack(raw, len(test))
    neutral = z["base"]
    prior = game.presentations(game.inputs(test))

    def merge(arr):
        return game.physical(np.exp(arr)).mean(axis=1)

    native = neutral.astype(np.float64)
    yield (
        "native",
        merge(game.logsoft(native[:, :4])),
        merge(game.logsoft(native[:, 4:].reshape(-1, 4, 4))),
    )
    for phase in p.STAGES:
        designs = []
        challenges = []
        for seed in p.SEEDS:
            name = f"{phase}-{seed}"
            joined = np.column_stack((z["design-" + name][:, :4], z["challenge-" + name][:, 4:]))
            a, b = game.policies(joined, neutral, prior)
            designs.append(merge(a))
            challenges.append(merge(b))
            yield name, designs[-1], challenges[-1]
        yield phase, np.mean(designs, axis=0), np.mean(challenges, axis=0)


def relative(train, m, test):
    """Mean within-menu advantage for each physical repair site. Use integer units."""
    count = Counter()
    total = Counter()
    for row, margin in zip(train, m, strict=True):
        worst = margin.min(-1)
        for i, v in zip(row["menu"], worst, strict=True):
            total[i] += 4 * int(v) - int(worst.sum())
            count[i] += 1
    score = {i: Fraction(total[i], 4 * count[i]) for i in count}
    return [min(row["menu"], key=lambda i: (-score.get(i, 0), i)) for row in test]


def variables(row, k):
    cut = row["removed"]
    return ((-1, -1), (-1, k), *((j, -1) for j in cut), *((j, k) for j in cut))


def ridge(train, m, test, penalty):
    """Equivalent to a full set of indicators. Columns unseen at training have zero weights."""
    terms = sorted({key for r in train for k in r["menu"] for key in variables(r, k)})
    lookup = {k: j for j, k in enumerate(terms)}

    def matrix(rows):
        result = np.zeros((4 * len(rows), len(terms)))
        for i, row in enumerate(rows):
            for j, k in enumerate(row["menu"]):
                ids = [lookup[x] for x in variables(row, k) if x in lookup]
                result[4 * i + j, ids] = 1.0
        return result

    x = matrix(train)
    y = m.reshape(-1, 4).astype(np.float64) / p.SCALE
    lhs = x.T @ x
    lhs.flat[:: len(terms) + 1] += penalty
    w = np.linalg.solve(lhs, x.T @ y)
    return (matrix(test) @ w).reshape(-1, 4, 4)


def controls(board):
    train, test = board["train"], board["test"]
    game.lessons(train, board["labels"])
    raw = np.asarray([v["margins"] for v in board["labels"]], np.int64)
    direction = int(np.bincount(raw.argmin(-1).reshape(-1), minlength=4).argmax())
    value = ridge(train, raw, test, p.settings()["ridge"])
    return (
        {
            "gain": choices(test, game.inputs(test)),
            "train-mean": relative(train, raw, test),
            "ridge": choices(test, value.min(-1)),
        },
        {"mode": [[direction] * 4 for _ in test], "ridge": axes(-value)},
    )


def summary(board, raw):
    test = board["test"]
    design, challenge = controls(board)
    for key, x, y in probabilities(test, raw):
        design[key] = choices(test, x)
        challenge[key] = axes(y)
    if set(design) != set(DESIGN) or set(challenge) != set(CHALLENGE):
        raise ValueError("Different baselines or policies")
    return dict(order=[r["id"] for r in test], restoration=design, diameter=challenge)


def verify(plan, pin):
    doc = p.inventory.read(p.PICKS, pin, p.LIMIT)
    job = doc["job"]
    board, _, prompts = experiment(plan, job["training"])
    if (
        doc["version"] != "support-choices-1"
        or job["plan"] != plan
        or job["protocol"] != p.PIN
        or doc["reader"] != source()
        or job["counts"] != list(sizes(len(board["test"])))
        or doc["scores"] != total(board)
    ):
        raise ValueError("Different score reader or experiment")
    raw = read_archive(doc["archive"])
    validate_runs(job, doc["runs"], raw, prompts)
    if p.encode(summary(board, raw)) != p.encode(doc["decisions"]):
        raise ValueError("Changed decisions")
    return board, doc["decisions"]
