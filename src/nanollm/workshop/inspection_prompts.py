"""Causal readout of a full 128-start ternary launch report with no alternatives."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile import inspection_training as dev
from atompile.fetch import digest
from nanollm.posttrain import text

from . import pattern_prefix as shared

p, common, prefix = dev.p, shared.common, shared.prefix
PROMPT = """S8 drives H16. Brake 925 pN nm. Edit one equal-mass cut to gain passes and lose none. Check one pass for damage.
Omitted rows 0 lower+, 1 lower-, 2 upper+, 3 upper-.
Cuts {word}
Starts by opening 0 through 15. Within each row use speed then torque, each moving + - then rest + -. 0 fails 1 thin pass 2 reserve
{bits}
Q index cut starts. Score cut 0-3 by tooth or condition 0-7 by opening."""
MARKER = " Q{j:02d} {w} {row}="
HEIGHT = 16
WIDTH = 384
USED = 377
MICRO = 4
PHRASES = (
    "speed moving +",
    "speed moving -",
    "speed rest +",
    "speed rest -",
    "torque moving +",
    "torque moving -",
    "torque rest +",
    "torque rest -",
)


def question(word, row):
    """Every query can attend to every observation. Each marker repeats one opening."""
    p.r.check([word], row[None], False)
    bits = "".join(map(str, row.tolist()))
    base = PROMPT.format(word=word, bits=bits)
    markers = [MARKER.format(j=j, w=w, row=bits[j * 8 : j * 8 + 8]) for j, w in enumerate(word)]
    return base, markers


def encode(codec, word, row, digits, *, exhaustive=False):
    ask, markers = question(word, row)
    base = codec.render(ask)
    whole = codec.encode(base + "".join(markers))
    first = codec.encode(base)
    ids = list(first)
    starts = []
    for marker in markers:
        part = codec.encode(marker)
        if len(part) != 9:
            raise ValueError("Marker width changed")
        ids.extend(part)
        starts.append(len(ids) - 1)
    if (
        not first
        or ids != whole
        or len(whole) != USED
        or len(starts) != HEIGHT
        or len(whole) > WIDTH
    ):
        raise ValueError("Mismatched prompt, width or causal markers")
    if exhaustive:
        prefix_text = base
        for j, pos in enumerate(starts):
            prefix_text += markers[j]
            # Every one of the eight single-token continuations is a tester move.
            # Only the first four digits can be designer moves.
            shared.checked(whole[: pos + 1], prefix_text, 16, codec, digits)
    return ask + "".join(markers), whole + [codec.pad] * (WIDTH - len(whole)), starts


def batch(codec, words, observed, *, exhaustive=False):
    p.r.check(words, observed, False)
    if (
        len(words) > p.WIDTH
        or p.game.CONDITIONS != PHRASES
        or tuple(prefix.WORDS) != tuple("ABCDEF01234567")
        or prefix.WIDTH != WIDTH
        or prefix.DEPTH != 2880
        or len(words) * WIDTH * prefix.DEPTH * 2 > prefix.LIMIT
    ):
        raise ValueError("Wrong GPT-OSS dimensions or launch order")
    vocab = [codec.single(q) for q in prefix.WORDS]
    if len(set(vocab)) != 14:
        raise ValueError("Ambiguous action vocabulary")
    records = [
        encode(codec, word, row, vocab[6:], exhaustive=exhaustive)
        for word, row in zip(words, observed, strict=True)
    ]
    texts, ids, loc = zip(*records, strict=True)
    tokens = np.array(ids, dtype=np.int64)
    positions = np.array(loc, dtype=np.int64)
    if len(set(texts)) != len(texts) or np.any(np.diff(positions, axis=1) != 9):
        raise ValueError("Duplicate or malformed questions")
    desc = dict(
        prompts=p.game.stamp(list(texts)),
        inputs=dev.mark(tokens),
        positions=dev.mark(positions),
        observations=dev.mark(observed),
        drafts=p.game.stamp(list(words)),
        width=WIDTH,
        used=USED,
        rows=len(ids),
        tokens=USED * len(ids),
        vocabulary=vocab,
        queries=HEIGHT,
        bytes=len(ids) * WIDTH * prefix.DEPTH * 2,
    )
    return prefix.Inputs(torch.from_numpy(tokens), torch.from_numpy(positions), desc)


def condition(words, observed, mode):
    p.r.check(words, observed, False)
    if mode not in ("train", *p.CASES) or len(words) != (p.TRAIN if mode == "train" else p.EVAL):
        raise ValueError("Use a complete registered split before grouping")
    return np.roll(observed, -1, axis=0) if mode == "shifted" else observed


def chunks(codec, tokenizer, words, observed, mode, *, exhaustive=False, reverse=False):
    live = condition(words, observed, mode)
    groups = range(len(words) // p.WIDTH)
    if shared.settings()["batch"] != p.GROUP or p.WIDTH % MICRO:
        raise ValueError("Changed scoring batch")
    source = {m.__name__: digest(Path(m.__file__)) for m in (dev, p, shared, common, prefix, text)}
    source[__name__] = digest(Path(__file__))
    for i in reversed(groups) if reverse else groups:
        s = p.group(i, mode == "train")
        tokens = batch(codec, words[s], live[s], exhaustive=exhaustive)
        info = dict(
            protocol=p.PIN,
            mode=mode,
            part=i,
            microbatch=MICRO,
            final_batch=p.GROUP,
            revision=codec.revision,
            tokenizer=tokenizer,
            tokens=tokens.description,
            source=source,
        )
        yield i, tokens, info


def training(bank, pin, ck, *, reverse=False, exhaustive=False):
    codec, tokenizer = common.encoder(ck)
    groups = {}
    for i, _, desc in chunks(
        codec, tokenizer, bank.words, bank.observed, "train", exhaustive=exhaustive, reverse=reverse
    ):
        groups[str(i)] = desc
        print("inputs", i, desc["tokens"]["inputs"], flush=True)
    return dict(training=pin, protocol=p.PIN, groups=groups)
