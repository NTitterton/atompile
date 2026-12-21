"""Read the blind 96-request benchmark and evaluate one placement per request."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from atompile import grade, resources

from .cycle_game import COUNT, ProposalSet
from .screen import COLUMNS, Ranker

QUESTIONS = "eeb2b2c406566522c964044768b7ef806d04990024152a1f5226a597d65cd5ab"
MENUS = resources.DRIVE_PREVIEW.with_name("cycle-questions.jsonl.gz")
POLICIES = ("first", "league", "delivered", "linear")
LINEAR = "604b803561db77b8aa0cc5e19145860183d111dac1a98d788481f56ace3daaca"


def _read(path, pin):
    raw = gzip.decompress(Path(path).read_bytes())
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"Unexpected benchmark contents at {path}")
    return raw


def example():
    """One training episode and its motion summaries, separate from the blind questions."""
    raw = resources.DRIVE_PREVIEW.with_name("cycle-play.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "815cdc1c89b6db5dc734065c612218c47aec2f392d74c6c894de882a580817e3"
    ):
        raise ValueError("Unexpected training example")
    return grade._load(raw)


def questions():
    """One dictionary per request. Only the question file is opened."""
    return list(grade._rows(_read(MENUS, QUESTIONS)))


def export(path):
    raw = _read(MENUS, QUESTIONS)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("xb") as f:
        f.write(raw)


def ranker():
    raw = resources.GEAR_LOOKUP.with_name("cycle-linear.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != LINEAR:
        raise ValueError("Different linear selector")
    return Ranker.from_dict(grade._load(raw))


def controls(policy, rows):
    """Reproduce an inexpensive baseline using the same tie order as the study."""
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    answers = {}
    model = ranker() if policy == "linear" else None
    for row in rows:
        q = ProposalSet.from_row(row)
        if model is not None:
            short = {r["code"]: r["short"] for r in row["proposals"]}
            answers[q.id] = model.choose(q.codes, short)["learned"]
            continue
        best = 0
        if policy != "first":
            j = COLUMNS.index("all_delivered" if policy == "delivered" else policy)
            best = max(range(COUNT), key=lambda i: round(q.short[i][j], 10))
        answers[q.id] = q.codes[best]
    return answers


def parse(data, rows):
    """Accept an ID-to-code object or the exact fit_cycles.py predictions."""
    values = grade._load(data)
    if not isinstance(values, dict) or values.keys() != {r["id"] for r in rows}:
        raise ValueError("Expect one entry per request with no missing or extra IDs")
    answers = {}
    for row in rows:
        q = ProposalSet.from_row(row)
        item = values[q.id]
        if isinstance(item, dict):
            if item.keys() != {"code", "probabilities"}:
                raise ValueError(f"Expected code and probabilities at {q.id}")
            p = item["probabilities"]
            if (
                not isinstance(p, list)
                or len(p) != COUNT
                or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in p)
                or not math.isclose(sum(p), 1, abs_tol=1e-8)
                or item["code"] != q.codes[np.argmax(np.round(p, 10))]
            ):
                raise ValueError(f"Code and probabilities disagree at {q.id}")
            item = item["code"]
        if item not in q.codes:
            raise ValueError(f"Expected a three-character code from the five proposals at {q.id}")
        answers[q.id] = item
    return answers


def save(answers, path):
    text = json.dumps(answers, allow_nan=False, indent=2) + "\n"
    parse(text, questions())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(text)


def draws(rows):
    """Resample whole requests with replacement inside each gear, load and speed cell."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["mesh"], r["load_pn_nm"], r["pitch_ps"]].append(i)
    if len(groups) != 24 or any(len(indices) != 4 for indices in groups.values()):
        raise ValueError("Unbalanced 96-request panel")
    rng = np.random.default_rng(210173)
    return np.concatenate(
        [rng.choice(ix, (8192, len(ix))) for _, ix in sorted(groups.items())], axis=1
    )


STATES = resources.DRIVE_PREVIEW.with_name("cycle-states.parquet")
PUBLIC = "2ad8d77ca4ed084da18f832da4aaf268f2f51a8e0dd37340861a185a168450c7"


def observations(rows):
    """Read GPT-OSS states for the blind prompts. No measured long outcomes are present."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from . import cycle_inputs as ci

    raw = STATES.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PUBLIC:
        raise ValueError("Unexpected prompt states")
    batch = pq.ParquetFile(pa.BufferReader(raw)).read(use_threads=False)
    if batch.schema != ci.SCHEMA or len(batch) != len(rows):
        raise ValueError("Different question count or prompt state schema")
    inputs = ci.Inputs(
        tuple(ProposalSet.from_row(q) for q in rows),
        tuple(q["mesh"] for q in rows),
        batch.column("hidden").combine_chunks().values.to_numpy().reshape(len(batch), ci.WIDTH),
    )
    if not inputs.to_table().equals(batch):
        raise ValueError("Question and state order disagree")
    return inputs


def learned(model, rows):
    """Make one choice per request using the frozen three-seed ensemble."""
    if model.branch == "joint":
        data = observations(rows)
        moves = [model.choose(q, hidden=h) for q, h in zip(data.requests, data.hidden, strict=True)]
    elif model.branch == "screen":
        moves = [model.choose(ProposalSet.from_row(q)) for q in rows]
    else:
        raise ValueError("Expected a joint or screen player")
    return {r["id"]: m.code for r, m in zip(rows, moves, strict=True)}
