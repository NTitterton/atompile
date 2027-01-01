"""Run the published Eight Signs weights on the separately registered repair ballot."""

from __future__ import annotations

import json
import time

import torch

from atompile import miss_transfer as t
from atompile.fetch import atomic_json, digest
from nanollm.rival import league

from . import sign_players as players

run, enc, p = players.run, players.enc, t.p
q = t.q


def prepare(ck, screen):
    source = t.m.settings()["sources"]
    job, _, training, _ = players.inputs(source[str(p.PLAN)], q.FIT)
    features, rows = q.inputs(screen)
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != training["plan"]["tokenizer"] or codec.revision != training["plan"]["revision"]:
        raise ValueError("Unregistered tokenizer")
    tokens = enc.batch(codec, rows, exhaustive=True)
    doc = dict(
        version="miss-questions-1",
        protocol=t.m.PIN,
        training=job,
        reader=t.source(),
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


def questions(ck, screen, pin, reserve):
    doc, *_ = prepare(ck, screen)
    if not pin:
        run.cache.budget(q.BOARD.parent, reserve, t.LIMIT)
    t.record(q.BOARD, doc, pin is not None)
    t.board(pin or digest(q.BOARD))
    print("drawings", len(doc["panel"]["cases"]), "controls", len(doc["panel"]["control"]))


def where(root, reverse):
    return root / ("repeat.json" if reverse else "first.json")


def read(root, pin, doc, reverse):
    path = where(root, reverse)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > t.LIMIT:
        raise ValueError("Missing or oversized output")
    saved = json.loads(path.read_bytes())
    t.unpack(saved["scores"])
    t.inspect(saved["record"], pin, doc, reverse, saved["scores"])
    return saved


def predict(root, models, ck, pin, *, reverse=False, reserve=10, guard=False):
    board = t.board(pin)
    doc, tokens, codec, training = prepare(ck, board["panel"]["screen"])
    if (
        p.encode(board) != p.encode(doc)
        or root.is_symlink()
        or models.is_symlink()
        or root.resolve().is_relative_to(models.resolve())
        or models.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Use registered questions and distinct model and output folders")
    with league.lock(root, verify=False), league.lock(models, verify=True):
        if any(x.is_symlink() for x in root.iterdir()):
            raise ValueError("Unexpected link")
        run.cache.budget(root, reserve, 2 * t.LIMIT)
        files = players.weights(models, training)
        first = read(root, pin, doc, False) if reverse else None
        if not reverse and where(root, True).exists():
            raise ValueError("Already started repeat")
        path = where(root, reverse)
        if path.exists():
            read(root, pin, doc, reverse)
            return
        with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
            net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
            torch.manual_seed(p.SEEDS[0])
            player = run.Player(net, codec)
            start = time.monotonic()
            states, prefix = enc.common.features(net, tokens, t.context(pin, doc), check)
            values = players.readouts(player, files, states, check, reverse)
            tape = t.pack({k: v.numpy() for k, v in values.items()})
            note = dict(
                prefix=prefix,
                order=t.c.order(reverse),
                raw=t.stamp(tape),
                seconds=time.monotonic() - start,
            )
            if first and (
                first["scores"] != tape or first["record"]["prefix"]["sha256"] != prefix["sha256"]
            ):
                raise ValueError("Different activations or logits")
            t.inspect(note, pin, doc, reverse, tape)
            atomic_json(path, dict(scores=tape, record=note))
            read(root, pin, doc, reverse)
            print(path.name, note["raw"], note["seconds"], flush=True)


def record(root, pin, *, verify, reserve=10):
    doc = t.board(pin)
    if root.is_symlink():
        raise ValueError("Invalid output folder")
    with league.lock(root, verify=True):
        first, second = (read(root, pin, doc, r) for r in (False, True))
    if first["scores"] != second["scores"]:
        raise ValueError("Disagreeing repair predictions")
    receipt = t.receipt(pin, doc, first["scores"], [first["record"], second["record"]])
    if not verify:
        run.cache.budget(t.CHOICES.parent, reserve, t.LIMIT)
    t.record(t.CHOICES, receipt, verify)
    print("logits", receipt["scores"], "replayed", receipt["checked"])
