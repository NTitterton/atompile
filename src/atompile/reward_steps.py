"""Keep drawings and learning procedure fixed while changing the simulation reward."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from . import brake_tasks as tasks
from . import eight_choices as prior
from .fetch import digest

d, p, score = tasks.d, tasks.p, tasks.score
e = prior.e
VERSION = "reward-steps-1"
CFG = Path("configs/reward-steps.json")
PIN = "e81483c9faa3f4ae75437efafb43b7eb1353d94f4ba1645cc05d91607a542195"
PRACTICE = Path("reports/reward-practice.json")
QUESTIONS = Path("reports/reward-questions.json")
RESULT = Path("reports/reward-fields.json")
TAPE = d.archive(RESULT)
STEPS = d.loads.PANELS
N = 240
M = 480
SHAPE = (N, 16, 16)
MAX = 46_000_000
LAYERS = ("coarse_fixed", "coarse_league", "fine_fixed", "fine_league")
CONTROLS = ("supervised", "league", "local", "zero")
METHODS = (*LAYERS, *CONTROLS)
SCALE = 2 * p.DIVISOR
EPOCHS = 8


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed matched training protocol")
    spec = json.loads(CFG.read_text())
    if (
        spec["version"] != VERSION
        or tuple(spec["practice"]["fields"]) != STEPS
        or tuple(spec["evaluation"]["fields"]) != STEPS
        or tuple(spec["fit"]["seeds"]) != p.SEEDS
        or tuple(spec["fit"]["stages"]) != LAYERS
        or tuple(spec["baselines"]) != CONTROLS
        or spec["fit"]["batch"] != p.GROUP
        or spec["fit"]["epochs"] != EPOCHS
        or spec["practice"]["count"] != N
        or spec["evaluation"]["count"] != M
        or any(Path(k).is_symlink() or digest(Path(k)) != h for k, h in spec["sources"].items())
    ):
        raise ValueError("Changed protocols or source games")
    return spec


def signature(values):
    if (
        not isinstance(values, np.ndarray)
        or values.shape != SHAPE
        or values.dtype != np.int64
        or values.min() < 0
        or values.max() > SCALE
    ):
        raise ValueError("Expected one integer payoff per action and opening")
    return hashlib.sha256(values.astype("<u4").tobytes()).hexdigest()


def select(drafts, seed):
    """Two of the 16 games for each missing site pair, sorted by the original index."""
    if len(drafts) != p.TRAIN or len(set(drafts)) != p.TRAIN:
        raise ValueError("Missing practice games")
    buckets = {k: [] for k in d.PAIRS}
    for i, q in enumerate(drafts):
        buckets[d.holes(q)].append(i)
    if any(len(group) != 16 for group in buckets.values()):
        raise ValueError("Unequal training pairs")
    rng = random.Random(seed)
    return sorted(i for group in buckets.values() for i in rng.sample(group, k=2))


def words(drafts, n):
    if (
        n not in (N, M)
        or len(drafts) != n
        or Counter(map(d.holes, drafts)) != dict.fromkeys(d.PAIRS, n // len(d.PAIRS))
    ):
        raise ValueError("Missing drawings or pairs")
    result = [w for q in drafts for w in d.choices(q)]
    if any(q.count("0") >= 12 for q in drafts) or len(set(map(e.cycle, result))) != n * 16:
        raise ValueError("A repeated or ineligible rotation")
    return result


def practice():
    spec = settings()
    pin = spec["sources"][str(p.TASKS)]
    table, drafts, data = tasks.locked(pin)
    if (
        table["training"] != spec["sources"][str(d.FIT)]
        or table["design"] != spec["sources"][str(d.PLAN)]
    ):
        raise ValueError("Mismatched source table")
    cases = drafts["train"]
    ix = select(cases, spec["practice"]["random"])
    chosen = [cases[i] for i in ix]
    completed = words(chosen, N)
    coarse = data[ix] * 2
    doc = dict(
        version=VERSION,
        protocol=PIN,
        source=digest(Path(__file__)),
        tasks=pin,
        indices=ix,
        drawings=chosen,
        completions=len(completed),
        words=d.stamp(completed),
        payoffs=signature(coarse),
        launches=len(completed) * 1280,
        control=d.REFERENCE,
    )
    return doc, coarse


def locked(pin):
    proposed = d.read(PRACTICE, pin)
    expected, coarse = practice()
    if d.encode(proposed) != d.encode(expected):
        raise ValueError("Different registration of training games")
    return proposed, coarse


def unseen(pin, past, blocked):
    """Exclude the initial neighborhoods and every intermediate or terminal drawing."""
    cfg = settings()
    doc, start = prior.locked(pin)
    if doc["job"]["plan"] != cfg["sources"][str(e.PLAN)]:
        raise ValueError("Different eight-move history")
    excluded = set(past)
    excluded.update(e.cycle(w) for i, v in enumerate(start) for w in e.neighborhood(v, i))
    before = len(excluded)
    excluded.update(
        e.cycle(w) for stages in doc["frames"].values() for stage in stages for w in stage
    )
    rng = random.Random(cfg["evaluation"]["random"])
    accept = set()
    counts = Counter(regular=0, balance=0, history=0, related=0)
    forms = [
        d.propose(rng, pair, excluded, blocked, accept, counts)
        for pair in d.PAIRS
        for _ in range(4)
    ]
    completed = words(forms, M)
    if accept != set(map(e.cycle, completed)) or not accept.isdisjoint(excluded):
        raise ValueError("Contaminated test drawing")
    return dict(
        version=VERSION,
        protocol=PIN,
        source=digest(Path(__file__)),
        previous=pin,
        earlier=len(past),
        neighborhoods=before - len(past),
        paths=len(excluded) - before,
        excluded=d.stamp(sorted(excluded)),
        balance=d.stamp(sorted(blocked)),
        rejected=dict(counts),
        rotations=len(accept),
        drawings=forms,
        words=d.stamp(completed),
    )


def fresh(pin):
    result = d.read(QUESTIONS, pin)
    forms = result["drawings"]
    if (
        result["version"] != VERSION
        or result["source"] != digest(Path(__file__))
        or result["protocol"] != PIN
        or not d.fingerprint(result["previous"])
        or result["words"] != d.stamp(words(forms, M))
        or [d.holes(q) for q in forms] != [pair for pair in d.PAIRS for _ in range(4)]
    ):
        raise ValueError("Unexpected test questions")
    return forms


def joint(a, b):
    """Twice the opening sum in microcredits. Keep half units until reduction."""
    flags = d.s.flags(a.robust & b.robust)
    payments = np.where(flags, a.rewards() + b.rewards(), 0)
    values = payments.reshape(16, 8).sum(1)
    if int(values.sum()) != score.dual(a, b)["credit"]:
        raise ValueError("Different joint credit")
    return values


def matrix(forms, rows):
    names = words(forms, N)
    if set(rows) != {d.REFERENCE, *names} or any(
        set(record) != set(STEPS) for record in rows.values()
    ):
        raise ValueError("Missing or additional fine measurements")
    values = []
    for name in [d.REFERENCE, *names]:
        a, b = (score.Result.unpack(rows[name][step]) for step in STEPS)
        if name != d.REFERENCE:
            values.append(joint(a, b))
    return np.stack(values).reshape(SHAPE)


def compare(coarse, fine):
    """Within-question change in rankings, preserving the action order for ties."""
    stamps = [signature(v) for v in (coarse, fine)]
    a, b = (v.sum(axis=2) for v in (coarse, fine))
    rows = np.arange(N)
    x, y = a.argmax(1), b.argmax(1)

    def diagnostic(scores):
        best = scores.max(1, keepdims=True)
        return dict(
            total=int(scores.sum()),
            oracle=int(best.sum()),
            unique=int(((scores == best).sum(1) == 1).sum()),
            zero=int(scores[:, 0].sum()),
        )

    ranks = Counter(1 + int((row > value).sum()) for row, value in zip(b, b[rows, x], strict=True))
    gaps = b[rows, y] - b[rows, x]
    return dict(
        coarse=diagnostic(a),
        fine=diagnostic(b),
        units=SCALE * 16,
        same=int((x == y).sum()),
        tied=int((gaps == 0).sum()),
        fine_loss=int(gaps.sum()),
        fine_ranks={str(i): ranks[i] for i in range(1, 17)},
        coarse_loss=int((a[rows, x] - a[rows, y]).sum()),
        changed=int((coarse != fine).sum()),
        coarse_table=stamps[0],
        fine_table=stamps[1],
    )


def results(training, coarse, data):
    fine = matrix(training["drawings"], data)
    return dict(
        comparison=compare(coarse, fine),
        payload=d.stamp(data),
        launches=training["launches"],
        control_launches=1280,
    ), fine


def games(summary):
    report = d.read(RESULT, summary)
    training, coarse = locked(report["practice"])
    data = d.read(TAPE, report["archive"], MAX, packed=True)
    fields, fine = results(training, coarse, data)
    if (
        report["version"] != VERSION
        or report["protocol"] != PIN
        or report["study"] != digest(Path(__file__))
        or any(d.encode(report[k]) != d.encode(v) for k, v in fields.items())
        or report["repeated"] != fields["launches"] + 1280
    ):
        raise ValueError("Training matrices changed")
    return training, coarse, fine


def order(seed, epoch):
    if (
        type(seed) is not int
        or seed not in p.SEEDS
        or type(epoch) is not int
        or not 0 <= epoch < EPOCHS
    ):
        raise ValueError("Unexpected seed or epoch")
    indices = list(range(N))
    random.Random(f"reward-steps-{seed}-{epoch}").shuffle(indices)
    return [indices[j : j + p.GROUP] for j in range(0, N, p.GROUP)]
