"""Compare both adapter sets on identical hidden states for all three views."""

from __future__ import annotations

import gzip
from pathlib import Path

from atompile import shuffled_choices as study
from atompile.fetch import digest

from . import paired_queries as engine
from . import shuffled_cuts as enc
from . import shuffled_fit as fit
from .indexed_fields import write_once

d, p = study.d, study.p
s = study.study
CLI = Path("scripts/workshop/shuffled_choices.py")


def setup(ck, models, pin):
    ticket, arms = study.fitted(pin)
    plan = arms["mixed"]["plan"]
    if plan["source"] != fit.source():
        raise ValueError("Shuffled trainer changed")
    rows = s.fresh(plan["questions"])
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != plan["tokenizer"] or codec.revision != p.REVISION:
        raise ValueError("Different model or tokenizer")
    groups = {}
    for view in s.VIEWS:
        for _, z, report in enc.chunks(codec, tokenizer, rows, "test", view):
            i = report["index"]
            if i in groups or report != ticket[i]:
                raise ValueError("Prompt identity changed")
            groups[i] = (z, report)
    if len(groups) != 6 or set(models) != set(s.ARMS):
        raise ValueError("Missing question group or model")
    weights = {
        study.key(name, arm): entry
        for arm, training in arms.items()
        for name, entry in engine.trained.weights(models[arm], training).items()
    }
    checked = study.expected(arms)
    if checked != {k: v[2] for k, v in weights.items()}:
        raise ValueError("Different adapter files")
    job = dict(
        protocol=s.PIN,
        source=digest(Path(study.__file__)),
        fit=pin,
        tokens=plan["prompts"],
        weights=checked,
        code={
            **engine.sources(),
            __name__: digest(Path(__file__)),
            enc.__name__: digest(Path(enc.__file__)),
            s.__name__: digest(Path(s.__file__)),
            "script": digest(CLI),
        },
    )
    return job, ticket, study.PLAYERS, weights, codec, groups.__getitem__


def record(root, context, report, tape, build, verify, reserve):
    if any(disk.is_symlink() or disk.exists() != verify for disk in (report, tape)):
        raise ValueError("Record with fresh paths or verify the existing pair")
    job, groups, players = context[:3]
    raw, checks = engine.collect(root, job, groups, players)
    packed = d.encode(raw)
    if len(packed) > study.LIMIT:
        raise ValueError("Score archive exceeds byte allowance")
    if not verify:
        engine.run.cache.budget(tape.parent, reserve, study.LIMIT + d.LIMIT)
        write_once(tape, gzip.compress(packed, compresslevel=6, mtime=0), False)
    sha = digest(tape)
    if d.read(tape, sha, study.LIMIT, packed=True) != raw:
        raise ValueError("Different exported score tape")
    doc = build(job, groups, raw, checks, sha)
    if len(d.encode(doc)) > d.LIMIT:
        raise ValueError("Excessive receipt")
    write_once(report, d.encode(doc), verify)
    print(report, digest(report), sha, flush=True)
