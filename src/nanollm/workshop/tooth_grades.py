"""Prepare the earlier examples and read all sixteen pass or fail forecasts per prompt."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from atompile import tooth_grades as task
from atompile.fetch import digest
from atompile.inspection_training import mark

from . import paired_queries as engine
from .indexed_fields import write_once

p, d = task.p, task.d
CLI = Path("scripts/workshop/tooth_grades.py")


def inputs(codec, rows, exhaustive):
    if len(rows) != task.N or codec.revision != p.REVISION:
        raise ValueError("Expected complete registered prompt groups")
    digits = [codec.single(x) for x in ("0", "1")]
    if len(set(digits)) != 2:
        raise ValueError("Two distinct response tokens required")
    data = []
    pos = []
    sizes = []
    texts = []
    for text, markers in rows:
        prompt = codec.render(text)
        ids = list(codec.encode(prompt))
        points = []
        for marker in markers:
            prompt += marker
            # Re-encode the full prompt so leading spaces and punctuation are unambiguous.
            added = list(codec.encode(prompt))
            if added[: len(ids)] != ids or len(added) <= len(ids):
                raise ValueError("Unstable option boundary")
            ids = added
            points.append(len(ids) - 1)
            if exhaustive and any(
                list(codec.encode(prompt + str(i))) != ids + [token]
                for i, token in enumerate(digits)
            ):
                raise ValueError("Digit is not a separate next token")
        if len(ids) > p.WIDTH or len(points) != p.COLS or codec.pad in ids:
            raise ValueError(f"Wrong prompt length or number of markers: {len(ids)}, {len(points)}")
        sizes.append(len(ids))
        pos.append(points)
        data.append(ids + [codec.pad] * (p.WIDTH - len(ids)))
        texts.append(prompt)
    ids = np.array(data, np.int64)
    positions = np.array(pos, np.int64)
    if (
        len(set(texts)) != task.N
        or ids.shape != (task.N, p.WIDTH)
        or positions.shape != (task.N, p.COLS)
    ):
        raise ValueError("Duplicate prompts or invalid padding")
    info = dict(
        rows=task.N,
        width=p.WIDTH,
        queries=p.COLS,
        inputs=mark(ids),
        positions=mark(positions),
        prompts=hashlib.sha256(d.encode(texts)).hexdigest(),
        tokens=sum(sizes),
        minimum=min(sizes),
        maximum=max(sizes),
        digits=digits,
        bytes=task.N * p.WIDTH * engine.enc.prefix.DEPTH * 2,
    )
    return engine.enc.prefix.Inputs(torch.from_numpy(ids), torch.from_numpy(positions), info)


def training(ck):
    deps = task.settings()["sources"]
    base, _, _, fit, _ = engine.trained.inputs(deps[str(p.TASKS)], deps[str(p.FIT)])
    codec, tokenizer = engine.enc.common.encoder(ck)
    if tokenizer != fit["plan"]["tokenizer"] or codec.revision != fit["plan"]["revision"]:
        raise ValueError("Different original tokenizer")
    return base, fit, codec, tokenizer


def batch(rows, index, codec, tokenizer, exhaustive=False):
    if type(index) is not int or not 0 <= index < task.GROUPS or len(rows) != len(task.FORMS):
        raise ValueError("Different test contexts")
    selection = rows[task.N * index : task.N * (index + 1)]
    tokens = inputs(codec, selection, exhaustive)
    group = dict(
        mode="tooth-grades",
        protocol=task.PIN,
        part=index,
        questions=d.stamp(selection),
        microbatch=p.MICRO,
        final_batch=p.GROUP,
        revision=codec.revision,
        tokenizer=tokenizer,
        tokens=tokens.description,
    )
    return tokens, group


def tokenize(templates, ck, pin, reverse=False):
    _, _, codec, tokenizer = training(ck)
    prompts = task.questions(templates)
    groups = {}
    for i in task.paired.sequence(task.GROUPS, reverse):
        _, note = batch(prompts, i, codec, tokenizer, True)
        groups[i] = note
    return dict(
        version="tooth-prompts-1",
        protocol=task.PIN,
        plan=pin,
        source=digest(Path(__file__)),
        prompts=d.stamp(prompts),
        groups=[groups[i] for i in sorted(groups)],
        queries=len(prompts) * 16,
        boundaries=len(prompts) * 32,
        tokens=sum(g["tokens"]["tokens"] for g in groups.values()),
    )


def write(plan, ck, verify, reserve):
    if task.TOKEN.is_symlink() or task.TOKEN.exists() != verify:
        raise ValueError("Expected a new token report or an existing verification target")
    doc = tokenize(task.load(plan), ck, plan, verify)
    if not verify:
        engine.run.cache.budget(task.TOKEN.parent, reserve, d.LIMIT)
    write_once(task.TOKEN, d.encode(doc), verify)
    print(task.TOKEN, digest(task.TOKEN), doc["queries"], doc["tokens"], flush=True)


def setup(plan, pin, ck, models):
    forms = task.load(plan)
    tokens = d.read(task.TOKEN, pin)
    rows = task.questions(forms)
    if (
        tokens["protocol"] != task.PIN
        or tokens["plan"] != plan
        or tokens["prompts"] != d.stamp(rows)
        or tokens["source"] != digest(Path(__file__))
    ):
        raise ValueError("Unmatched token ledger")
    base, fit, codec, tokenizer = training(ck)
    players = task.DESIGNERS
    files = {name: v for name, v in engine.trained.weights(models, fit).items() if name in players}
    job = dict(
        protocol=task.PIN,
        plan=plan,
        tokens=pin,
        fit=base["fit"],
        source=digest(Path(task.__file__)),
        code={
            **engine.sources(),
            **base["code"],
            __name__: digest(Path(__file__)),
            "script": digest(CLI),
        },
        weights={k: v[2] for k, v in files.items()},
    )

    def make(i):
        return batch(rows, i, codec, tokenizer)

    return job, tokens["groups"], players, files, codec, make
