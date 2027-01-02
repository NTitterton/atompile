"""Use the matching prompt and checkpoint for each neighborhood presentation."""

from __future__ import annotations

import gzip
from pathlib import Path

from atompile import outer_choices as choices
from atompile.fetch import digest

from . import outer_training as trainer
from . import paired_queries as engine
from .indexed_fields import write_once

o, p, d = choices.o, choices.p, choices.d
CLI = Path("scripts/workshop/outer_choices.py")


def setup(models, fit, ck, view):
    if view not in o.VIEWS:
        raise ValueError("Unknown view")
    result = choices.models(fit)
    team = result["views"][view]
    if team["plan"]["source"] != trainer.source():
        raise ValueError("Different training code")
    questions = result["questions"]
    ticket = d.read(o.TOKENS, result["prompts"])
    codec, tokenizer = trainer.enc.common.encoder(ck)
    trainer.validate_ticket(ticket, view, questions, tokenizer)
    if codec.revision != p.REVISION or tokenizer != team["plan"]["tokenizer"]:
        raise ValueError("Different model or tokenizer")
    rows = o.reward.fresh(questions)
    groups = choices.inputs(ticket, view, rows)
    players, _ = trainer.workdirs(models, view)
    saved = engine.trained.weights(players, team)
    weights = choices.members(team)
    paths = {key: saved[key] for key in weights}
    if (
        set(paths) != set(choices.PLAYERS) - {"base"}
        or {k: v[2] for k, v in paths.items()} != weights
    ):
        raise ValueError("Missing designer weights")
    job = dict(
        protocol=o.PIN,
        questions=questions,
        fit=fit,
        tokens=result["prompts"],
        view=view,
        source=digest(Path(choices.__file__)),
        weights=weights,
        code={
            **trainer.source(),
            **engine.sources(),
            "reader": digest(CLI),
            __name__: digest(Path(__file__)),
        },
    )
    batches = {
        i: (batch, plan)
        for i, batch, plan in trainer.enc.chunks(codec, tokenizer, rows, "test", view)
    }
    if [batches[i][1] for i in range(len(groups))] != groups:
        raise ValueError("Rebuilt prompts do not match")
    return job, groups, choices.PLAYERS, paths, codec, batches.__getitem__


def record(root, models, fit, ck, verify, reserve):
    if root.is_symlink() or any(
        f.is_symlink() or f.exists() != verify for f in (choices.REPORT, choices.RAW)
    ):
        raise ValueError("Record new outputs or verify existing decisions")
    jobs, raw, checks = {}, {}, {}
    for view in o.VIEWS:
        job, groups, players = setup(models, fit, ck, view)[:3]
        jobs[view] = job
        raw[view], checks[view] = engine.collect(root / view, job, groups, players)
    payload = d.encode(raw)
    if len(payload) > choices.paired.LIMIT:
        raise ValueError("Oversized digit scores")
    if not verify:
        engine.run.cache.budget(choices.REPORT.parent, reserve, choices.paired.LIMIT + d.LIMIT)
        write_once(choices.RAW, gzip.compress(payload, compresslevel=6, mtime=0), False)
    sha = digest(choices.RAW)
    if d.read(choices.RAW, sha, choices.paired.LIMIT, packed=True) != raw:
        raise ValueError("Different raw scores")
    report = choices.receipt(jobs, raw, checks, sha)
    body = d.encode(report)
    if len(body) > d.LIMIT:
        raise ValueError("Oversized decision record")
    write_once(choices.REPORT, body, verify)
    print(
        choices.REPORT, digest(choices.REPORT), report["readouts"], report["identical"], flush=True
    )
