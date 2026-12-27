"""Measure what one prompt component contributes to predicting a gear fault."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, program, repair

from . import compare, study

CONFIG = game.ROOT / "configs/repair-sensors.json"
PIN = "bd0be0c326c229397a36a11c83454595f0acba268eff42ad59cadcef3efa5ed1"
PROMPTS = ("full", "table", "contact", "blind")
POLICIES = ("base", "sft", "league")
CONTRASTS = (
    ("full", "table"),
    ("full", "contact"),
    ("full", "blind"),
    ("contact", "blind"),
    ("table", "blind"),
)
HEADER = "mode state work_check ratio peak_phase support_nN min_r/sigma work_error delivery"
BLIND = "No measurements supplied. Predict the first failure."


def settings():
    cfg = json.loads(CONFIG.read_bytes())
    if (
        digest(CONFIG) != PIN
        or cfg["training"] != study.PIN
        or tuple(cfg["policies"]) != POLICIES
        or tuple(cfg["conditions"]) != PROMPTS
    ):
        raise ValueError("Different contact or motion study")
    return cfg


def first_failure(line, label):
    """Use just the text visible at this start, including any rounded readings."""
    cells = line.split()
    if len(cells) < 2 or cells[0] != label:
        raise ValueError("Unexpected launch order")
    if cells[1] in ("unseated", "collision", "slipped"):
        return cells[1]
    if len(cells) != 9 or cells[1] != "completed" or cells[2] not in ("ok", "bad"):
        raise ValueError("Unexpected launch row")
    ratio, phase, support, mindist = map(float, cells[3:7])
    if not np.isfinite([ratio, phase, support, mindist]).all():
        raise ValueError("Nonfinite motion reading")
    if cells[2] == "bad":
        return "work_balance"
    if mindist < 0.68:
        return "clearance"
    if support > 8.0:
        return "support"
    if not 0.95 <= ratio <= 1.05:
        return "ratio"
    if phase > 0.30:
        return "phase"
    return None


def variants(prompt):
    lines = prompt.split("\n")
    if (
        len(lines) != 23
        or not lines[6].startswith("Closest cold-start pair ")
        or lines[7] != HEADER
        or not lines[12].startswith("A pass requires")
    ):
        raise ValueError("Expected a complete first observation")
    failures = [
        first_failure(row, k)
        for row, k in zip(lines[8:12], ("warm+", "warm-", "cold+", "cold-"), strict=True)
    ]
    read = program.diagnosis([{"failed": [f] if f else []} for f in failures])
    return dict(
        full=prompt,
        table="\n".join(lines[:6] + lines[7:]),
        contact="\n".join(lines[:7] + lines[12:]),
        blind="\n".join([*lines[:6], BLIND, *lines[12:]]),
    ), read


def examples(dataset):
    """Only the released first attempts of the three 120B policies."""
    db = Snapshot(dataset, sha256=settings()["dataset"])
    rows = {}
    n = study.settings()["evaluation"]["sessions"]
    for b in db.batches("edits", "test"):
        for r in b.to_pylist():
            k = r["policy"]
            if k not in POLICIES or r["candidate"] != 1:
                continue
            if r["id"] in rows:
                raise ValueError("Duplicate first move")
            rows[r["id"]] = r
    if len(rows) != n * len(POLICIES):
        raise ValueError("Missing first moves")
    out = []
    for i in range(n):
        group = {k: rows[f"repair.{i:03}.{k}"] for k in POLICIES}
        original = group["base"]
        b, s = repair.assignment(i)[:2]
        prompts, read = variants(original["prompt"])
        if prompts["blind"] != program.describe(b, s, None) or b != game.Build(
            **original["before"]
        ):
            raise ValueError("Wrong installation")
        for k, entry in group.items():
            if entry["policy"] != k or any(
                entry[t] != original[t] for t in ("prompt", "before", "diagnosis", "input_tokens")
            ):
                raise ValueError("Different initial request")
        out.append(
            dict(
                index=i,
                inputs=prompts,
                diagnosis=original["diagnosis"],
                interpreted=read,
                reference={
                    k: v["probabilities"][0][: len(program.FAULTS)] for k, v in group.items()
                },
            )
        )
    return out


def identity(prompts):
    if not prompts or any(not isinstance(x, str) or not x for x in prompts):
        raise ValueError("Missing diagnosis prompts")
    return dict(plan=PIN, inputs=fingerprint(prompts), count=len(prompts))


def check(p, n):
    a = np.asarray(p, dtype=np.float64)
    if (
        a.shape != (n, len(program.FAULTS))
        or not np.isfinite(a).all()
        or (a <= 0).any()
        or not np.allclose(a.sum(1), 1.0, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("Expected normalized fault probabilities")
    return a


def stats(prob, label):
    pred = prob.argmax(1)
    correct = pred == label
    logp = np.log(prob[np.arange(len(label)), label])
    matrix = np.zeros((len(program.FAULTS),) * 2, dtype=int)
    np.add.at(matrix, (label, pred), 1)
    return (
        dict(correct=int(correct.sum()), loss=-float(logp.mean()), confusion=matrix.tolist()),
        dict(correct=correct.astype(float), logp=logp),
    )


def measure(items, records):
    cfg = settings()
    n = len(items)
    if n != study.settings()["evaluation"]["sessions"] or [r["index"] for r in items] != list(
        range(n)
    ):
        raise ValueError("Incorrect session order")
    if set(records) != set(PROMPTS):
        raise ValueError("Missing conditions")
    for p in PROMPTS:
        rec = records[p]
        if rec["identity"] != identity([r["inputs"][p] for r in items]) or set(
            rec["policies"]
        ) != set(POLICIES):
            raise ValueError("Mismatched inputs or policies")
    truth = np.array([r["diagnosis"] for r in items])
    if truth.dtype.kind not in "iu" or truth.min() < 0 or truth.max() >= len(program.FAULTS):
        raise ValueError("Invalid first diagnosis")
    take = compare.resample()
    results = {}
    for k in POLICIES:
        info, groups = {}, {}
        for p in PROMPTS:
            prob = check(records[p]["policies"][k], n)
            info[p], groups[p] = stats(prob, truth)
        original = check([r["reference"][k] for r in items], n)
        repeated = check(records["full"]["policies"][k], n)
        exact = dict(
            same_first=int((original.argmax(1) == repeated.argmax(1)).sum()),
            max_error=float(np.abs(original - repeated).max()),
        )
        pairs = {
            a + "-" + b: {
                m: compare.paired(groups[a][m], groups[b][m], take) for m in ("logp", "correct")
            }
            for a, b in CONTRASTS
        }
        results[k] = dict(summary=info, paired=pairs, reproduction=exact)
    return dict(
        plan=PIN,
        analysis=digest(Path(__file__)),
        predictions=fingerprint(records),
        dataset=cfg["dataset"],
        model=cfg["model"],
        sessions=n,
        classes=list(program.FAULTS),
        frequencies=np.bincount(truth, minlength=len(program.FAULTS)).tolist(),
        table_parser_correct=sum(r["interpreted"] == r["diagnosis"] for r in items),
        primary=results["league"]["paired"]["full-table"]["logp"],
        results=results,
    )
