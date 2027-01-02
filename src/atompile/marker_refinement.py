"""Regrade the original shuffled comparison with two finer contact fields."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import reward_results as paired
from . import separate_scores as prior
from .fetch import digest

d, r, s = paired.d, paired.r, prior.s
CFG = Path("configs/marker-refinement.json")
PIN = "c976e45f34dce3dc64875ba8cc42cc742534f57503e6526520de65ec5804a644"
VERSION = "marker-refinement-1"
PLAN = Path("reports/marker-refinement-plan.json")
REPORT = Path("reports/marker-refinement.json")
TAPE = d.archive(REPORT)
PRIMARY, CONTROL = "separate", "ordinary"
METHODS = (PRIMARY, CONTROL, "fixed", "supervised", "reversed", "local")
CREDIT, N = paired.CREDIT, prior.N


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed refinement protocol")
    doc = json.loads(CFG.read_bytes())
    if (
        doc["version"] != VERSION
        or doc["primary"] != list(METHODS[:2])
        or list(doc["methods"]) != list(METHODS)
        or doc["repeats"] != 2
        or doc["steps"] != list(r.STEPS)
        or doc["loads_pN_nm"] != list(d.loads.LOADS)
        or doc["questions"] != N
        or doc["starts"] != paired.score.N
        or doc["resample"]["ranks"] != list(paired.RANKS)
    ):
        raise ValueError("Unexpected submissions, simulation or credit rule")
    return doc


def submitted(methods, new, earlier, scores):
    """Map the physical choices back to cuts. Never treat a displayed index as a cut."""
    if set(methods) != set(METHODS):
        raise ValueError("Require all six submissions")
    out = {}
    for label, path in methods.items():
        if label == "local":
            ids = scores["indices"]["local"]
        else:
            family, view, key = path
            records = {"ordinary": earlier, "separate": new}[family]
            ids = records[view]["designer"][key]
        if len(ids) != N or any(type(i) is not int or not 0 <= i < len(d.ACTIONS) for i in ids):
            raise ValueError("Invalid physical answer")
        out[label] = [d.ACTIONS[i] for i in ids]
    return out


def roster(forms, actions):
    d.names(forms, "test")
    if set(actions) != set(METHODS) or any(len(a) != N for a in actions.values()):
        raise ValueError("Missing decisions")
    names = [d.REFERENCE]
    for i, form in enumerate(forms):
        names.extend(dict.fromkeys(d.complete(form, actions[k][i]) for k in METHODS))
    if len(set(names)) != len(names):
        raise ValueError("Repeated calibration or drawing")
    return names


def original(forms, actions, records, summary):
    observations = {}
    for k in METHODS:
        selected = [records[d.complete(form, c)] for form, c in zip(forms, actions[k], strict=True)]
        credits = [int(w.rewards().sum()) for w in selected]
        counts = [w.robust.bit_count() for w in selected]
        target = summary[k]
        if sum(credits) != target["credit"] or sum(counts) != target["robust"]:
            raise ValueError("Different coarse results")
        observations[k] = dict(credits=credits, counts=counts)
    return observations


def plan():
    cfg = settings()
    inputs = cfg["earlier"]
    chosen = d.read(s.PRED, inputs[str(s.PRED)])
    baseline = d.read(s.original.PRED, inputs[str(s.original.PRED)])
    scores = d.read(s.RESULT, inputs[str(s.RESULT)])
    fields = inputs[str(s.original.GEARS)]
    if (
        scores["choices"] != inputs[str(s.PRED)]
        or scores["reference"] != inputs[str(s.original.PRED)]
        or scores["simulation"] != fields
        or scores["plan"] != inputs[str(s.PLAN)]
        or chosen["plan"] != scores["plan"]
        or baseline["plan"] != scores["plan"]
    ):
        raise ValueError("Different source for the shuffled comparison")
    _, forms, records = prior.prior.read(fields, scores["reference"], baseline)
    actions = submitted(cfg["methods"], chosen["choices"], baseline["choices"], scores)
    names = roster(forms, actions)
    summary = {}
    for k, path in cfg["methods"].items():
        if k == "local":
            summary[k] = scores["controls"]["local"]
        else:
            family, view, key = path
            group = "ordinary" if family == "ordinary" else "views"
            summary[k] = scores[group][view][key]
    coarse = original(forms, actions, records, summary)
    if [
        a - b for a, b in zip(coarse[PRIMARY]["credits"], coarse[CONTROL]["credits"], strict=True)
    ] != scores["paired"]:
        raise ValueError("Original paired scores changed")
    return dict(
        version=VERSION,
        protocol=PIN,
        previous=inputs,
        source=digest(Path(__file__)),
        forms=forms,
        actions=actions,
        words=names,
        coarse=coarse,
        launches=len(names) * 1280,
    )


def locked(pin):
    doc = d.read(PLAN, pin)
    if d.encode(doc) != d.encode(plan()):
        raise ValueError("Altered launch list")
    return doc


def sensitivity(forms, gaps):
    """Draw within position pairs, keeping every method attached to the same question."""
    spec = settings()["resample"]
    width = spec["block"]
    if [d.holes(q) for q in forms] != [pair for pair in d.PAIRS for _ in range(width)] or (
        set(gaps) != set(METHODS[1:])
        or any(
            v.shape != (N,) or v.dtype != np.int64 or np.any(v < -CREDIT) or np.any(v > CREDIT)
            for v in gaps.values()
        )
    ):
        raise ValueError("Expected paired scores in site order")
    gen = np.random.default_rng(spec["seed"])
    table = np.stack([gaps[k] for k in METHODS[1:]], axis=1)
    samples = np.empty((spec["draws"], table.shape[1]), dtype=np.int64)
    first = np.arange(0, N, width)[None, :, None]
    for i in range(0, len(samples), 160):
        part = samples[i : i + 160]
        index = first + gen.integers(width, size=(len(part), len(d.PAIRS), width), dtype=np.int64)
        part[:] = table[index].sum(axis=(1, 2))
    bands = {}
    divisor = N * CREDIT
    for key, col in zip(METHODS[1:], samples.T, strict=True):
        ordered = np.sort(col)
        limits = [int(ordered[i - 1]) for i in spec["ranks"]]
        bands[key] = dict(
            sha256=hashlib.sha256(col.astype("<i8").tobytes()).hexdigest(),
            limits=limits,
            interval=[n / divisor for n in limits],
        )
    return dict(**spec, divisor=divisor, bands=bands)


def transitions(before, after):
    """Rows count the coarse outcomes. Columns count the joint fine outcomes."""
    if before.shape != after.shape or before.ndim != 1:
        raise ValueError("Mismatched results")
    codes = 3 * (np.sign(before) + 1) + (np.sign(after) + 1)
    return np.bincount(codes, minlength=9).reshape(3, 3).tolist()


def grade(doc, raw):
    forms, actions = doc["forms"], doc["actions"]
    names = roster(forms, actions)
    if names != doc["words"] or set(names) != set(raw) or doc["launches"] != len(names) * 1280:
        raise ValueError("Incomplete refinement")
    outcomes = {name: paired.observed(pair) for name, pair in raw.items()}
    policies, measurements = {}, {}
    for k in METHODS:
        seq = [outcomes[d.complete(q, a)] for q, a in zip(forms, actions[k], strict=True)]
        mask, reward = (np.stack(v) for v in zip(*seq, strict=True))
        measurements[k] = mask, reward
        credit = int(reward.sum())
        policies[k] = dict(
            credit=credit,
            mean=credit / (N * CREDIT),
            robust=int(mask.sum()),
            by_question=reward.sum(axis=1).tolist(),
            robust_by_question=mask.sum(axis=1).tolist(),
        )
    matches, gaps = {}, {}
    former = doc["coarse"]
    for k in METHODS[1:]:
        same = np.asarray(actions[PRIMARY]) == np.asarray(actions[k])
        result, gap = paired.compare(measurements[PRIMARY], measurements[k], same)
        coarse = np.asarray(former[PRIMARY]["credits"], dtype=np.int64) - former[k]["credits"]
        if np.any(coarse[same] != 0):
            raise ValueError("Identical physical answers with different scores")
        matches[k] = dict(
            **result,
            transitions=transitions(coarse, gap),
            coarse_mean=int(coarse.sum()) / (N * prior.UNIT),
        )
        gaps[k] = gap
    check = sensitivity(forms, gaps)
    won = paired.passed(matches[CONTROL]["change"], check["bands"][CONTROL]["limits"][0])
    return dict(
        questions=N,
        unique=len(names) - 1,
        control=d.REFERENCE,
        launches=doc["launches"],
        payload=d.stamp(raw),
        denominator=N * CREDIT,
        policies=policies,
        against=matches,
        sensitivity=check,
        primary=list(METHODS[:2]),
        transition_order=["loss", "tie", "win"],
        improved=won,
    )


def rebuild(pin, doc, raw):
    if not d.fingerprint(pin):
        raise ValueError("Missing plan digest")
    return dict(
        version=VERSION,
        plan=pin,
        protocol=PIN,
        scoring=digest(Path(__file__)),
        paired=digest(Path(paired.__file__)),
        **grade(doc, raw),
    )


def checked(pin):
    result = d.read(REPORT, pin)
    doc = locked(result["plan"])
    data = d.read(TAPE, result["archive"], r.MAX, packed=True)
    expected = rebuild(result["plan"], doc, data)
    if any(d.encode(result[k]) != d.encode(v) for k, v in expected.items()) or (
        result["repeated"] != result["launches"]
        or result["job"]["plan"] != result["plan"]
        or result["job"]["protocol"] != PIN
    ):
        raise ValueError("Different published comparisons")
    return result
