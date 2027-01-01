"""Frozen Eight Signs players at new torque settings. No optimizer or labels."""

from __future__ import annotations

import json
import time
from hashlib import sha256

import numpy as np
import torch

from atompile import torque_bids as t
from atompile.fetch import atomic_json, digest
from atompile.inspection_training import mark
from nanollm.rival import league

from . import sign_players as players

run, enc, p = players.run, players.enc, t.p
SIZE = 1_000_000


def render(codec, x, shift, digits):
    """Use the original template verbatim and audit both next digits at every marker."""
    pairs = [(p.LABELS[j], x["estimate_udeg"][j]) for j in p.sequence(shift)]
    prompt = enc.PROMPT.format(
        mass=x["mass_mDa"],
        level=x["nominal_pN_nm"],
        forecast="\n".join(f"{label} {value:05d}" for label, value in pairs),
    )
    text = codec.render(prompt)
    ids = codec.encode(text)
    if len(ids) != 199:
        raise ValueError("Unexpected header length")
    positions = []
    for label, value in pairs:
        marker = enc.MARKER.format(label=label, angle=value)
        seq = codec.encode(marker)
        prompt += marker
        text += marker
        ids.extend(seq)
        positions.append(len(ids) - 1)
        if (
            len(seq) != 7
            or codec.encode(text) != ids
            or any(codec.encode(text + str(i)) != ids + [digit] for i, digit in enumerate(digits))
        ):
            raise ValueError("Changed query boundary")
    if len(ids) != enc.USED or len(positions) != enc.HEIGHT:
        raise ValueError("Changed signed context")
    return prompt, ids + [codec.pad] * (enc.WIDTH - enc.USED), positions


def batch(codec, rows):
    t.workload(rows)
    vocab = [codec.single(q) for q in enc.prefix.WORDS]
    n = len(rows) * len(p.SHIFTS)
    size = n * enc.WIDTH * enc.prefix.DEPTH * 2
    if (
        n % p.GROUP
        or size > enc.prefix.LIMIT
        or enc.WIDTH != enc.prefix.WIDTH
        or tuple(enc.prefix.WORDS) != tuple("ABCDEF01234567")
        or len(set(vocab)) != 14
    ):
        raise ValueError("Changed query partition or action vocabulary")
    parts = [render(codec, row["inputs"], s, vocab[6:8]) for row in rows for s in p.SHIFTS]
    texts, ids, loc = zip(*parts, strict=True)
    if len(set(texts)) != n:
        raise ValueError("Repeated context")
    tokens = np.asarray(ids, np.int64)
    pos = np.asarray(loc, np.int64)
    desc = dict(
        prompts=sha256(p.encode(list(texts))).hexdigest(),
        inputs=mark(tokens),
        positions=mark(pos),
        width=enc.WIDTH,
        used=enc.USED,
        rows=n,
        tokens=n * enc.USED,
        vocabulary=vocab,
        queries=enc.HEIGHT,
        bytes=size,
    )
    return enc.prefix.Inputs(torch.from_numpy(tokens), torch.from_numpy(pos), desc)


def prepare(ck):
    cfg = t.plan()
    job, _, training, _ = players.inputs(cfg["sources"][str(p.PLAN)], cfg["sources"][str(p.FIT)])
    rows, old, _ = t.panel()
    codec, tokenizer = enc.common.encoder(ck)
    if tokenizer != training["plan"]["tokenizer"] or codec.revision != training["plan"]["revision"]:
        raise ValueError("Unregistered tokenizer")
    control = enc.batch(codec, old, exhaustive=True)
    ext = batch(codec, old)
    if (
        ext.description != control.description
        or not torch.equal(ext.ids, control.ids)
        or not torch.equal(ext.lengths, control.lengths)
    ):
        raise ValueError("Cannot reproduce original controls")
    groups = [batch(codec, rows[part]) for part in t.GROUPS]
    board = dict(
        version="torque-bids-questions-1",
        protocol=t.PIN,
        training=job,
        source=t.source(),
        revision=codec.revision,
        tokenizer=tokenizer,
        control=ext.description,
        groups=[g.description for g in groups],
        cases=rows,
        labels=list(p.LABELS),
        shifts=list(p.SHIFTS),
        microbatch=enc.MICRO,
        final_batch=p.GROUP,
    )
    return board, groups, codec, training


def questions(ck, pin, reserve):
    board, *_ = prepare(ck)
    if pin:
        t.board(pin)
        if t.BOARD.read_bytes() != p.encode(board):
            raise ValueError("Different tokens")
    else:
        run.cache.budget(t.BOARD.parent, reserve, SIZE)
        t.write(t.BOARD, board, SIZE)
        t.board(digest(t.BOARD))
    print("questions", digest(t.BOARD), t.CONTEXTS, t.DIRECTIONS)


def where(root, i, reverse):
    return root / (("reverse" if reverse else "forward") + f"-{i}.json")


def read(root, pin, board, i, reverse):
    path = where(root, i, reverse)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > SIZE:
        raise ValueError("Expected bounded regular score file")
    obj = json.loads(path.read_bytes())
    block = obj["scores"]
    note = obj["record"]
    t.arrays(block, i)
    t.inspect(note, pin, board, i, reverse, block)
    return obj


def predict(root, models, ck, pin, *, reverse=False, reserve=10, guard=False):
    board = t.board(pin)
    checkboard, groups, codec, training = prepare(ck)
    if (
        p.encode(checkboard) != p.encode(board)
        or root.is_symlink()
        or models.is_symlink()
        or root.resolve().is_relative_to(models.resolve())
        or models.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Use the original questions and separate output directories")
    with league.lock(root, verify=False), league.lock(models, verify=True):
        if any(x.is_symlink() for x in root.iterdir()):
            raise ValueError("Unexpected link")
        run.cache.budget(root, reserve, 2 * SIZE)
        files = players.weights(models, training)
        if reverse:
            for i in range(2):
                read(root, pin, board, i, False)
        elif any(where(root, i, True).exists() for i in range(2)):
            raise ValueError("Already started the repeat")
        with run.blocks.Guard(mib=run.fit.CAP_MIB, reserve=run.fit.RESERVE, local=guard) as check:
            net = run.blocks.Weights(run.backbone.checkpoint("gpt-oss", ck))
            torch.manual_seed(p.SEEDS[0])
            player = run.Player(net, codec)
            for i in (1, 0) if reverse else (0, 1):
                path = where(root, i, reverse)
                if path.exists():
                    read(root, pin, board, i, reverse)
                    continue
                start = time.monotonic()
                states, prefix = enc.common.features(
                    net, groups[i], t.context(pin, board, i), check
                )
                values = players.readouts(player, files, states, check, reverse)
                scores = t.tobytes({k: v.numpy() for k, v in values.items()}, i)
                note = dict(
                    prefix=prefix,
                    order=t.policy.order(reverse),
                    raw=t.stamp(scores),
                    seconds=time.monotonic() - start,
                )
                if reverse:
                    forward = read(root, pin, board, i, False)
                    if (
                        forward["scores"] != scores
                        or forward["record"]["prefix"]["sha256"] != prefix["sha256"]
                    ):
                        raise ValueError("Different activations or logits")
                t.inspect(note, pin, board, i, reverse, scores)
                atomic_json(path, dict(scores=scores, record=note))
                read(root, pin, board, i, reverse)
                print("repeat" if reverse else "first", i, note["raw"], note["seconds"], flush=True)
                del states, values, scores


def record(root, pin, *, verify, reserve=10):
    board = t.board(pin)
    if root.is_symlink():
        raise ValueError("Invalid output directory")
    blocks, runs = {}, []
    with league.lock(root, verify=True):
        for reverse in (False, True):
            for i in (1, 0) if reverse else (0, 1):
                data = read(root, pin, board, i, reverse)
                if reverse and blocks[str(i)] != data["scores"]:
                    raise ValueError("Prediction mismatch")
                blocks[str(i)] = data["scores"]
                runs.append(data["record"])
    receipt = t.receipt(pin, board, blocks, runs)
    if not verify:
        run.cache.budget(t.PICKS.parent, reserve, SIZE)
        t.write(t.PICKS, receipt, SIZE)
    elif p.encode(receipt) != t.PICKS.read_bytes():
        raise ValueError("Local outputs disagree with public scores")
    t.recover(pin, digest(t.PICKS))
    print("predictions", digest(t.PICKS), receipt["scores"])
