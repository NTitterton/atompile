"""Keep the released user text and record the precise marker positions in each tokenizer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from atompile import direct_events as d
from atompile.fetch import digest
from nanollm.posttrain import text


class Inputs(NamedTuple):
    ids: np.ndarray
    lengths: np.ndarray
    positions: np.ndarray
    legal: np.ndarray
    labels: np.ndarray
    note: dict


def encoder(model, ck):
    if model not in d.MODELS:
        raise ValueError("Unknown checkpoint")
    spec = json.loads(Path("configs/models.json").read_bytes())[model]
    file = ck / model / spec["revision"] / "tokenizer.json"
    tok = spec["files"]["tokenizer.json"]
    if file.stat().st_size != tok["bytes"] or "sha256:" + digest(file) != tok["checksum"]:
        raise ValueError("Expected pinned tokenizer")
    codec = text.Encoding(model, ck)
    if codec.revision != spec["revision"]:
        raise ValueError("Wrong revision")
    return codec, dict(checkpoint=spec["model"], revision=codec.revision, tokenizer=digest(file))


def raw_digest(matrix):
    return hashlib.sha256(matrix.tobytes()).hexdigest()


def tokens(codec, split, rows, *, exhaustive=False):
    spec = d.e.definition(split)
    packet = d.e.transfer.lines(rows)
    if spec.sha256 != d.e.files.digest(packet) or len(rows) != spec.count:
        raise ValueError("Changed questions")
    sequence = d.markers(split)
    words = sequence.options
    choices = [codec.single(x) for x in words]
    if len(set(choices)) != len(words) or codec.pad in choices:
        raise ValueError("Changed answer alphabet")
    source = "".join(sequence.text)
    left = codec.render(rows[0]["prompt"])
    suffix = []
    first = codec.encode(left)
    offsets = []
    for phrase in sequence.text:
        left += phrase
        suffix += codec.encode(phrase)
        prefix = first + suffix
        if codec.encode(left) != prefix:
            raise ValueError("Marker changes prefix")
        offsets.append(len(suffix) - 1)
        if exhaustive:
            for k, token in zip(words, choices, strict=True):
                if codec.encode(left + k) != prefix + [token]:
                    raise ValueError("Answer is not a continuation at this marker")
    ids = []
    for row in rows:
        plain = codec.render(row["prompt"])
        original = codec.encode(plain)
        complete = original + suffix
        if not original or complete != codec.encode(plain + source):
            raise ValueError("Changed prompt or suffix")
        ids.append(complete)
    lengths = np.array([len(x) for x in ids], dtype="<i8")
    w = d.width(int(lengths.max()))
    x = np.full((len(ids), w), codec.pad, dtype="<i8")
    for i, v in enumerate(ids):
        x[i, : len(v)] = v
    positions = lengths[:, None] - len(suffix) + np.array(offsets, dtype="<i8")
    allowed = d.legal(split, rows)
    if positions.min() < 1 or (positions[:, -1] != lengths - 1).any():
        raise ValueError("Invalid marker positions")
    answer = np.array(choices, dtype="<i8")
    groups = d.blocks(len(rows), w)
    note = dict(
        prompts=spec.sha256,
        markers=list(sequence.text),
        options=list(words),
        codes=choices,
        continuations=len(choices) * len(sequence.text),
        suffix=suffix,
        offsets=offsets,
        rows=len(rows),
        tokens=int(lengths.sum()),
        longest=int(lengths.max()),
        shortest=int(lengths.min()),
        width=w,
        blocks=[list(g) for g in groups],
        padded=sum((b - a + d.FINAL - 1) // d.FINAL * d.FINAL * w for a, b in groups),
        queries=len(rows) * len(offsets),
        scores=len(rows) * len(offsets) * len(words),
        ids=raw_digest(x),
        lengths=raw_digest(lengths),
        positions=raw_digest(positions),
        allowed=raw_digest(allowed),
        permitted=[int(allowed.sum(1).min()), int(allowed.sum(1).max())],
    )
    return Inputs(x, lengths, positions, allowed, answer, note)


def encode(archive, ck, *, reverse=False):
    import tokenizers

    cfg = d.settings()
    sources = {
        "library": digest(Path(d.__file__)),
        "encoder": digest(Path(__file__)),
        "tokenizers": tokenizers.__version__,
    }
    db = d.e.evidence(archive, sha256=d.ARCHIVE)
    models = {}
    for model in d.MODELS[:: -1 if reverse else 1]:
        codec, spec = encoder(model, ck)
        tasks = {}
        for k in tuple(d.e.EVENTS)[:: -1 if reverse else 1]:
            rows = d.e.questions(db, k)
            note = tokens(codec, k, rows, exhaustive=True).note
            tasks[k] = note
            print(model, k, note["tokens"], note["scores"], flush=True)
        if sum(x["rows"] for x in tasks.values()) != cfg["prompts"]:
            raise ValueError("Incomplete prompt inventory")
        models[model] = dict(
            spec=spec,
            tasks=tasks,
            total={
                field: sum(x[field] for x in tasks.values())
                for field in ("rows", "tokens", "padded", "queries", "continuations", "scores")
            },
        )
    return dict(
        version="direct-prompts-1",
        protocol=d.PIN,
        questions=d.ARCHIVE,
        sources=sources,
        models=models,
    )
