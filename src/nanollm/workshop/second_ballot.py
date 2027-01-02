"""Use the frozen Eight Signs weights on three lighter mass groups."""

from __future__ import annotations

import torch

from atompile import second_ballot as contest
from atompile.fetch import atomic_json, digest
from nanollm.rival import league

from . import miss_players as miss
from . import sign_controls as replay
from . import sign_players as players

rules = contest.controls
study = contest.STUDY

t, e = contest.t, contest.e

run, enc, p = players.run, players.enc, t.p
q = t.q


def prepare(ck, search):
    source = t.m.settings()["sources"]
    job, _, training, _ = players.inputs(source[str(p.PLAN)], q.FIT)
    features, rows = contest.inputs(search)
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != training["plan"]["tokenizer"] or codec.revision != training["plan"]["revision"]:
        raise ValueError("Unregistered tokenizer")
    tokens = enc.batch(codec, rows, exhaustive=True)
    doc = dict(
        version="second-ballot-prompts-1",
        protocol=e.PIN,
        training=job,
        reader=contest.source(),
        revision=codec.revision,
        tokenizer=tokenizer,
        tokens=tokens.description,
        panel=features,
        labels=list(p.LABELS),
        shifts=list(p.SHIFTS),
        microbatch=enc.MICRO,
        final_batch=p.GROUP,
    )
    return doc, tokens, codec, training


def questions(ck, search, pin, reserve):
    doc, *_ = prepare(ck, search)
    if not pin:
        run.cache.budget(e.QUESTIONS.parent, reserve, t.LIMIT)
    t.record(e.QUESTIONS, doc, pin is not None)
    contest.board(pin or digest(e.QUESTIONS))
    print("drawings", len(doc["panel"]["cases"]), "controls", len(doc["panel"]["control"]))


def inputs(pin, ck):
    board = contest.board(pin)
    doc, tokens, codec, training = prepare(ck, board["panel"]["search"])
    if p.encode(board) != p.encode(doc):
        raise ValueError("Changed registered questions")
    reference = rules.history(doc)
    old, ids, _, previous, _ = reference
    i, original, plan = next(enc.chunks(codec, doc["tokenizer"], old, "test", exhaustive=True))
    if i != 0 or plan != previous["plan"] or plan["microbatch"] != len(p.SHIFTS):
        raise ValueError("Changed historical contexts")
    k = len(p.SHIFTS)
    for j, target in enumerate(ids, t.q.ROWS - len(ids)):
        new, prior = slice(j * k, (j + 1) * k), slice(target * k, (target + 1) * k)
        if not torch.equal(tokens.ids[new], original.ids[prior]) or not torch.equal(
            tokens.lengths[new], original.lengths[prior]
        ):
            raise ValueError("Different control tokens")
    return doc, tokens, codec, training, reference, original


def predict(root, models, ck, pin, *, reverse=False, reserve=10, guard=False):
    if (
        root.is_symlink()
        or models.is_symlink()
        or root.resolve().is_relative_to(models.resolve())
        or models.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Separate model and prediction directories")
    data = inputs(pin, ck)
    doc, _, _, training, reference, _ = data
    with league.lock(root, verify=False), league.lock(models, verify=True):
        if any(x.is_symlink() for x in root.iterdir()):
            raise ValueError("Unexpected link")
        run.cache.budget(root, reserve, 2 * t.LIMIT)
        files = players.weights(models, training)
        path = miss.where(root, reverse)
        first = miss.read(root, pin, doc, False) if reverse else None
        if not reverse and miss.where(root, True).exists():
            raise ValueError("Already started repeat")
        if path.exists():
            result = miss.read(root, pin, doc, reverse)
        else:
            with run.blocks.Guard(
                mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard
            ) as check:
                net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
                result = replay.compute(study, pin, data, files, net, reverse, check)
                t.inspect(result["record"], pin, doc, reverse, result["scores"])
                atomic_json(path, result)
                if miss.read(root, pin, doc, reverse) != result:
                    raise ValueError("Changed local record")
        if reverse:
            replay.audit(study, pin, doc, reference, first, result)
        print(path.name, result["record"]["raw"], result["record"]["seconds"], flush=True)


def record(root, pin, *, verify, reserve=10):
    api = contest
    doc = api.board(pin)
    if root.is_symlink():
        raise ValueError("Unexpected link")
    with league.lock(root, verify=True):
        first, second = (miss.read(root, pin, doc, r) for r in (False, True))
    review = replay.audit(study, pin, doc, rules.history(doc), first, second)
    receipt = api.receipt(pin, doc, first["scores"], [first["record"], second["record"]])
    dest = e.CHOICES
    extra = contest.CONTROL
    if not verify:
        run.cache.budget(dest.parent, reserve, 2 * t.LIMIT)
        if dest.exists() or extra.exists():
            raise ValueError("Use fresh destinations")
    t.record(extra, review, verify)
    t.record(dest, dict(receipt, controls=digest(extra)), verify)
    contest.locked(pin, digest(dest))
    comparison = review["comparison"]
    print(
        "original",
        review["original_group"],
        "new",
        review["retained"],
        "mixed differences",
        comparison["changed"],
        "of",
        comparison["total"],
    )
