"""A second evaluation of fixed Five Brake answers, including numerical sensitivity."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import brake_results as original
from . import brake_transfer as transfer
from .fetch import digest

d, p, score = transfer.d, transfer.p, transfer.score
PIN = "e85e80ef472e7c7f720433264e1ac1cbbbe30ed1c32aab1e8310071784f2456c"
CONFIG = Path("configs/fine-cuts.json")
CHOICES = Path("reports/fine-cuts-choices.json")
RESULT = Path("reports/fine-cuts.json")
TAPE = d.archive(RESULT)
PLAYERS = ("league", "supervised", "fixed", "local")
METHODS = ("20fs", *transfer.PANELS, "joint")
CREDIT = d.s.N * d.SCALE
SCALE = {m: CREDIT * (2 if m == "joint" else 1) for m in METHODS}
LABELS = ("loss", "tie", "win")
MAX = 14_000_000


def settings():
    if CONFIG.is_symlink() or digest(CONFIG) != PIN:
        raise ValueError("Different protocol")
    cfg = json.loads(CONFIG.read_text())
    if (
        cfg["version"] != "fine-cuts-1"
        or cfg["panel"] != "test"
        or cfg["drawings"] != p.TEST
        or tuple(cfg["players"]) != PLAYERS
        or cfg["observations"]
        != dict(
            grid=[1, 1],
            step_fs=[5, 1.25],
            openings=16,
            starts=128,
            brakes_pN_nm=list(d.loads.LOADS),
            traversals=2,
        )
        or p.SEED_RESAMPLE != 27010174
        or p.DRAWS != 20000
    ):
        raise ValueError("Wrong readings or policy list")
    for name, stamp in cfg["sources"].items():
        file = Path(name)
        if file.is_symlink() or not file.is_file() or digest(file) != stamp:
            raise ValueError("Different input " + name)
    return cfg


def schedule(drafts, moves):
    d.names(drafts, "test")
    if not set(PLAYERS) <= moves.keys() or any(len(moves[k]) != len(drafts) for k in PLAYERS):
        raise ValueError("One complete choice list per player required")
    rows = []
    words = {d.REFERENCE: None}
    for i, draft in enumerate(drafts):
        choices = {k: moves[k][i] for k in PLAYERS}
        for key in PLAYERS:
            w = d.complete(draft, choices[key])
            if w == d.REFERENCE:
                raise ValueError("Control in random panel")
            words[w] = None
        rows.append(dict(index=i, draft=draft, choices=choices))
    return dict(drawings=rows, measure=list(words))


def selection(tasks, ballot, deep=True):
    cfg = settings()
    pin = cfg["sources"][str(d.PLAN)]
    if deep:
        doc, drafts = transfer.game.verify(tasks, ballot)
    else:
        doc = d.read(p.PRED, ballot, p.LIMIT)
        drafts = d.read(d.PLAN, pin)["drafts"]
    if doc["job"]["plan"] != tasks or doc["design"] != pin:
        raise ValueError("Different committed actions or tasks")
    plan = schedule(drafts["test"], doc["votes"]["test"])
    return dict(
        version="fine-cuts-choices-1",
        protocol=PIN,
        design=pin,
        tasks=tasks,
        ballot=ballot,
        rules=digest(Path(__file__)),
        players=list(PLAYERS),
        **plan,
    )


def locked(pin, deep=False):
    chosen = d.read(CHOICES, pin)
    if d.encode(selection(chosen["tasks"], chosen["ballot"], deep)) != d.encode(chosen):
        raise ValueError("Must use the committed choices without revision")
    return chosen


def outcomes(a, b, c):
    """Integer credit, coverage and pass identities. The joint numerator covers both steps."""
    values = {}
    for k, record in zip(METHODS[:3], (a, b, c), strict=True):
        values[k] = (int(record.rewards().sum()), record.robust)
    pair = score.dual(b, c)
    values["joint"] = (pair["credit"], int(pair["mask"], 16))
    return values


def movements(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Need matching lists of starts")
    saved = added = lost = 0
    for ab, bb in zip(a, b, strict=True):
        saved += (ab & bb).bit_count()
        added += (bb & ~ab).bit_count()
        lost += (ab & ~bb).bit_count()
    return dict(shared=saved, gained=added, lost=lost, neither=len(a) * 128 - saved - added - lost)


def order(old, new, same):
    if not len(old) or old.shape != new.shape or old.shape != same.shape or same.dtype != np.bool_:
        raise ValueError("Comparison must use the same cases")
    if np.any(old[same]) or np.any(new[same]):
        raise ValueError("Same design must get the same score")
    table = np.zeros((3, 3), np.int64)
    np.add.at(table, (np.sign(old) + 1, np.sign(new) + 1), 1)
    return dict(
        rows=list(LABELS),
        columns=list(LABELS),
        counts=table.tolist(),
        identical=int(same.sum()),
        different_tie=int(table[:, 1].sum() - same.sum()),
        reversals=int(table[0, 2] + table[2, 0]),
    )


def sensitivity(drafts, differences):
    """Keep drawings paired across policies and simulation settings on every draw."""
    n = len(drafts)
    if n != p.TEST or len(set(drafts)) != n or set(differences) != set(METHODS):
        raise ValueError("Need every policy comparison")
    keys = (*METHODS, "change")
    denominators = {**SCALE, "change": 2 * CREDIT}
    for k, delta in differences.items():
        if (
            delta.shape != (n,)
            or delta.dtype != np.int64
            or np.any(delta < -SCALE[k])
            or np.any(delta > SCALE[k])
        ):
            raise ValueError("Invalid comparison")
    groups = {pair: [] for pair in d.PAIRS}
    for i, w in enumerate(drafts):
        groups[d.holes(w)].append(i)
    if any(len(g) != 4 for g in groups.values()):
        raise ValueError("Need four examples per position pair")
    rows = np.asarray(list(groups.values()), dtype=np.int64)
    samples = np.empty((p.DRAWS, len(keys)), dtype=np.int64)
    delta = np.column_stack(
        [*(differences[k] for k in METHODS), differences["joint"] - 2 * differences["20fs"]]
    )
    gen = np.random.Generator(np.random.PCG64(p.SEED_RESAMPLE))
    for start in range(0, p.DRAWS, 200):
        target = samples[start : start + 200]
        picks = gen.integers(0, 4, (len(target), 120, 4), dtype=np.int64)
        idx = rows[np.arange(120)[None, :, None], picks]
        target[:] = delta[idx].sum(axis=(1, 2))
    out = {}
    for j, k in enumerate(keys):
        values = samples[:, j]
        stamp = hashlib.sha256(values.astype("<i8").tobytes()).hexdigest()
        ordered = np.sort(values)
        limits = [original.at(ordered, q) for q in (25, 975)]
        divisor = denominators[k] * 1000 * n
        out[k] = dict(
            groups=120,
            per_group=4,
            draws=p.DRAWS,
            seed=p.SEED_RESAMPLE,
            sha256=stamp,
            below=int((values < 0).sum()),
            zero=int((values == 0).sum()),
            above=int((values > 0).sum()),
            scaled=limits,
            denominator=divisor,
            range=[v / divisor for v in limits],
        )
    if out["20fs"] != original.resample(drafts, differences["20fs"]):
        raise ValueError("Coarse resampling has changed")
    return out


def compare(assignments, observations):
    n = len(assignments["league"])
    if set(assignments) != set(PLAYERS) or not n or any(len(v) != n for v in assignments.values()):
        raise ValueError("Need the same number of drawings")
    measures = {}
    gaps = {k: {} for k in PLAYERS[1:]}
    coverage = {}
    for method in METHODS:
        values = {}
        masks = {}
        actors = {}
        for k, words in assignments.items():
            entries = [observations[w][method] for w in words]
            x = np.array([credit for credit, _ in entries], np.int64)
            ids = [mask for _, mask in entries]
            if (
                any(not 0 <= v <= score.ALL for v in ids)
                or np.any(x < 0)
                or np.any(x > SCALE[method])
            ):
                raise ValueError("Invalid starts or score")
            robust = sum(v.bit_count() for v in ids)
            values[k] = x
            masks[k] = ids
            actors[k] = dict(
                credit=int(x.sum()),
                mean=int(x.sum()) / (n * SCALE[method]),
                robust=robust,
                starts=robust / n,
            )
        coverage[method] = masks
        for k in PLAYERS:
            actors[k]["from_screen"] = movements(coverage["20fs"][k], masks[k])
        matches = {}
        for k in PLAYERS[1:]:
            same = np.asarray(assignments[k]) == np.asarray(assignments["league"])
            gap = values["league"] - values[k]
            gaps[k][method] = gap
            matches[k] = dict(
                mean=int(gap.sum()) / (n * SCALE[method]),
                win=int((gap > 0).sum()),
                tie=int((gap == 0).sum()),
                loss=int((gap < 0).sum()),
                starts=movements(masks[k], masks["league"]),
                transition=order(gaps[k]["20fs"], gap, same),
            )
        measures[method] = dict(players=actors, against=matches, divisor=n * SCALE[method])
    return measures, gaps


def summarize(plan, coarse, raw):
    if set(raw) != set(plan["measure"]) or any(
        set(entry) != set(transfer.PANELS) for entry in raw.values()
    ):
        raise ValueError("Incomplete fine measurements")
    assignments = {k: [] for k in PLAYERS}
    for row in plan["drawings"]:
        for k in PLAYERS:
            assignments[k].append(d.complete(row["draft"], row["choices"][k]))
    source = set(w for values in assignments.values() for w in values)
    if source & {d.REFERENCE} or source | {d.REFERENCE} != set(raw) or not source <= set(coarse):
        raise ValueError("Unassigned wheel or missing control")
    observations = {}
    for word in plan["measure"]:
        steps = [score.Result.unpack(raw[word][k]) for k in transfer.PANELS]
        if word != d.REFERENCE:
            observations[word] = outcomes(coarse[word], *steps)
    draws, gaps = compare(assignments, observations)
    targets = gaps["supervised"]
    delta = targets["joint"] - 2 * targets["20fs"]
    n = len(plan["drawings"])
    mean = int(delta.sum()) / (2 * n * CREDIT)
    primary = draws["joint"]["against"]["supervised"]["mean"]
    initial = draws["20fs"]["against"]["supervised"]["mean"]
    if not math.isclose(primary - initial, mean, abs_tol=1e-15):
        raise ValueError("Inconsistent change")
    return dict(
        scores=draws,
        questions=n,
        unique=len(source),
        reference=d.REFERENCE,
        launches=len(raw) * 1280,
        gaps={k: v.tolist() for k, v in targets.items()},
        primary=primary,
        original=initial,
        change=mean,
        sensitivity=sensitivity([row["draft"] for row in plan["drawings"]], targets),
    )


def evaluate(plan, test, raw):
    drafts = [row["draft"] for row in plan["drawings"]]
    measured = transfer.game.tasks.load_rows("test", plan["design"], test, drafts, plan["ballot"])
    return summarize(plan, measured, raw)
