"""Attribute lost passes to one endpoint score at a time, keeping every legal pair."""

from __future__ import annotations

import collections
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from . import chain_lookup as lookup
from . import exchange_tables as db
from . import integrity
from .fetch import digest

q = lookup.q
api, task, t = q.api, q.task, q.t
DATA = "ee2767b61b50804e1b990a0a236d82351473faeff57af9def2c21e8864d7556d"
WEIGHTS = "3c03bb89abf51354fecf40005ae11162befc40dc0cbe6cc563b6368f0b7b63be"
FIT = "726bd267a06ad39b915c31e7f8a9877655daa6ac39e7c79e2b18be4dddce6ca0"
VOTES = "0dd2166bae506b850a5a4595bf92eb1b9eb81f596c55511338c7088e7f43ae27"
POLICIES = ("prior", "cut", "fill", "both")
SEEDS = t.SEEDS


def mix(panel, learned):
    """Hold scores on either side at the physical prior before maximizing over pairs."""
    fixed = panel.fixed()
    values = np.asarray(learned)
    if values.shape != fixed.shape or values.dtype.kind != "f" or not np.isfinite(values).all():
        raise ValueError("Need one learned rating for every visible endpoint")
    plus = np.array([label[1] == "+" for label in panel.labels])
    if not plus.any() or plus.all():
        raise ValueError("Both kinds of endpoint required")
    return {
        "prior": fixed,
        "cut": np.where(plus, fixed, values),
        "fill": np.where(plus, values, fixed),
        "both": values,
    }


def effects(passes):
    """Split the change equally over the two possible orders for replacing the scores."""
    if set(passes) != set(POLICIES):
        raise ValueError("Two original and two mixed rankings required")
    rates = [np.asarray(passes[k]) for k in POLICIES]
    if any(
        x.shape != rates[0].shape or x.ndim != 1 or not len(x) or x.dtype.kind != "b" for x in rates
    ):
        raise ValueError("Mismatched paired verdicts")
    p, c, f, b = [x.astype(int) for x in rates]
    gain = b - p
    cut = (c - p) + (b - f)
    fill = (f - p) + (b - c)
    if not np.array_equal(cut + fill, 2 * gain):
        raise ValueError("Incomplete accounting")
    return dict(
        change=int(gain.sum()),
        cut=int(cut.sum()) / 2,
        fill=int(fill.sum()) / 2,
        interaction=int((b - f - c + p).sum()),
        improved=int(np.sum(gain > 0)),
        lost=int(np.sum(gain < 0)),
        rescued_by_fixed_cut=int(np.sum((p == 1) & (b == 0) & (f == 1))),
        rescued_by_fixed_fill=int(np.sum((p == 1) & (b == 0) & (c == 1))),
        rescued_by_either=int(np.sum((p == 1) & (b == 0) & (f == 1) & (c == 1))),
    )


def inspect_moves(rows, measurements, panel, moves, old):
    """One observation per drawing, including failed measures and exact ties."""
    if len(moves) != len(rows) or len(panel.index) != len(rows):
        raise ValueError("Different drawing coverage")
    chosen = []
    for i, (r, x, j) in enumerate(zip(rows, measurements, moves, strict=True)):
        if type(j) is not int or not 0 <= j < len(r["pairs"]):
            raise ValueError("Invalid nomination")
        a, b = r["pairs"][j]
        cut, fill = r["chains"][a], r["chains"][b]
        if (cut[0], fill[0]) != (-1, 1) or len(cut[1]) != len(fill[1]):
            raise ValueError("Unexpected cut and fill")
        chosen.append(
            (
                panel.labels[panel.index[i, a]],
                panel.labels[panel.index[i, b]],
                len(fill[1]),
                cut[-1],
                fill[-1],
                int(x[j, :8].min()),
                int(x[j, 8:].min()),
            )
        )
    cuts, fills, length, cost, gain, weak, other = zip(*chosen, strict=True)
    selected = np.array(weak)
    rotated = np.array(other)
    scores = selected >= 2000
    picked = collections.Counter(x[:-4] for x in fills)
    record = dict(
        drawings=len(rows),
        decisions=api.fingerprint(moves),
        passed=int(scores.sum()),
        rotated=int((rotated >= 2000).sum()),
        unresolved=int((selected == t.FAILED).sum()),
        losses=int((selected < 0).sum()),
        mean_reward=round(float(t.bounded(selected).mean()), 10),
        estimated_cut_ppm=float(np.median(cost)),
        estimated_fill_ppm=float(np.median(gain)),
        net_negative=int(np.sum(np.asarray(gain) < np.asarray(cost))),
        length={str(k): n for k, n in sorted(collections.Counter(length).items())},
        distinct_cut_sites=len(set(k[:-4] for k in cuts)),
        distinct_fill_sites=len(picked),
        common_fills=sorted(picked.items(), key=lambda kv: (-kv[1], kv[0]))[:5],
        seen_cut_label=sum(k in old for k in cuts),
        seen_fill_label=sum(k in old for k in fills),
    )
    return record, scores, rotated >= 2000


def check_scores(rows, gains, panel, scores, old, original=None):
    stats = {}
    passes, rotated = {}, {}
    for tag, z in mix(panel, scores).items():
        moves = q.a.choices(rows, panel.project(z))
        if original is not None and tag in ("prior", "both") and moves != original[tag]:
            raise ValueError("Nomination disagrees with frozen test choices")
        stats[tag], passes[tag], rotated[tag] = inspect_moves(rows, gains, panel, moves, old)
    return dict(rankings=stats, changes=effects(passes), rotated_changes=effects(rotated))


def load_split(source, split):
    rows, gains = [], []
    for r, _, x in db.measured(source, split):
        if x is None:
            raise ValueError("Empty drawing")
        rows.append(db.inventory(r))
        gains.append(x)
    panel = task.catalog(rows)
    if panel.stats(rows) != task.SHAPE[split]:
        raise ValueError("Different split")
    return rows, gains, panel


def report(dataset: Path, weights: Path):
    archive = db.evidence(dataset, sha256=DATA)
    stamp = integrity.verify(weights, sha256=WEIGHTS)
    if (
        stamp["experiment"] != integrity.CHAIN_PLAYERS
        or digest(weights / "training.json") != FIT
        or digest(weights / "choices.json") != VOTES
    ):
        raise ValueError("Different archive")
    train = load_split(archive, "train")
    test = load_split(archive, "test")
    table = weights / "logits"
    train_panel = train[2]
    old = set(train_panel.labels)
    current = test[2].labels
    spec = lookup.read(weights / "training.json", 4_000_000)["run"]["prefix_plan"]
    note = lookup.read(weights / "choices.json", 2_000_000)
    if (
        api.fingerprint(list(train_panel.labels)) != spec["labels"]
        or api.fingerprint(train_panel.index.tolist()) != spec["indices"]
        or [r["id"] for r in test[0]] != note["ids"]
        or list(current) != lookup.read(weights / "codes.json", 2_000_000)
    ):
        raise ValueError("Different problem or prompt order")
    base = load_file(table / "base.safetensors")["design"]
    train_scores = {}
    runs = {}
    for seed in SEEDS:
        top = load_file(table / f"guided-{seed}-scores.safetensors")["league"]
        z = task.policy(train_panel, "guided", top, base)
        train_scores[seed] = z
        runs[str(seed)] = {"train": check_scores(*train, z, old)}
    overlap = sorted(old.intersection(current))
    lookup_a = dict(zip(train_panel.labels, range(len(train_panel.labels)), strict=True))
    lookup_b = dict(zip(current, range(len(current)), strict=True))
    common_a = [lookup_a[k] for k in overlap]
    common_b = [lookup_b[k] for k in overlap]
    for way in q.WAYS:
        logits = load_file(table / f"{way}.safetensors")
        lookup.dictionary(list(current), logits, note["labels"])
        predictions = note["answers"][way]["designers"]
        for seed in SEEDS:
            name = f"guided-league-{seed}"
            z = task.policy(test[2], "guided", logits[name], logits["base"])
            scores = check_scores(
                *test, z, old, {"prior": predictions["prior"], "both": predictions[name]}
            )
            delta = train_scores[seed][common_a] - z[common_b]
            scores["identical"] = int(np.count_nonzero(delta == 0))
            scores["largest_difference"] = float(np.max(np.abs(delta)))
            runs[str(seed)][way] = scores
    return dict(
        version="chain-diagnosis-1",
        data=DATA,
        weights=WEIGHTS,
        training=FIT,
        votes=VOTES,
        shared_labels=len(overlap),
        results=runs,
    )
