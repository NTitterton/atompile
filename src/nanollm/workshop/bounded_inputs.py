"""Tokenize fresh gear endpoints without reading measurements or any policy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import new_wheels as w
from . import single_prefix as enc

t = w.t
TOKENS = Path("reports/bounded-inputs.json")


def resolve(plan):
    _, rows = w.frozen(plan)
    panel = w.a.game.catalog(rows)
    stats = panel.stats(rows)
    if not (stats[0] == 96 and max(enc.SUBSET) < stats[2] <= stats[1] <= 3840 and stats[3] == 1920):
        raise ValueError("Changed fresh chain counts")
    for order in ("reverse", "interleave"):
        alternate = w.a.game.catalog(rows, order=order)
        if alternate.labels != panel.labels or not np.array_equal(
            w.a.game.back(rows, alternate.index, order), np.where(panel.index >= 0, panel.index, 0)
        ):
            raise ValueError("Reordering changed a prompt")
    return rows, panel


def prepare(ck, plan, *, full=True):
    rows, panel = resolve(plan)
    codec, tokenizer = enc.e.common.encoder(ck)
    h, tails, vocab = enc.encode(codec, panel, full=full)
    count = len(panel.labels)
    original = json.loads(enc.TOKENS.read_bytes())["train"]
    if any(
        original[k] != v
        for k, v in dict(
            revision=codec.revision,
            tokenizer=tokenizer,
            header=h[0].tolist(),
            vocabulary=vocab,
            group=enc.GROUP,
            tail=enc.TAIL,
        ).items()
    ):
        raise ValueError("Changed checkpoint or prompts")
    ref = enc.e.g.read(enc.settings()["pins"][str(enc.SPECS)])
    # A new physical exchange can still use rounded local descriptions seen in training.
    familiar = {}
    for part in ("train", "test"):
        previous = w.a.game.catalog([r for _, r in ref[part]])
        overlap = set(previous.labels).intersection(panel.labels)
        familiar[part] = dict(
            distinct=len(overlap),
            instances=int(
                np.isin(panel.index, [i for i, k in enumerate(panel.labels) if k in overlap]).sum()
            ),
        )
    drawings, chains, _, trades = panel.stats(rows)
    receipt = dict(
        version="bounded-inputs-2",
        protocol=w.a.RULES,
        split="fresh",
        inventory=plan,
        revision=codec.revision,
        tokenizer=tokenizer,
        drawings=drawings,
        chains=chains,
        distinct=count,
        trades=trades,
        labels=t.fingerprint(list(panel.labels)),
        indices=t.fingerprint(panel.index.tolist()),
        gears=t.fingerprint([r["id"] for r in rows]),
        inputs=t.fingerprint(tails.tolist()),
        header=h[0].tolist(),
        vocabulary=vocab,
        tail=enc.TAIL,
        group=enc.GROUP,
        tokens=enc.HEADER + enc.TAIL * count,
        independent_tokens=(enc.HEADER + enc.TAIL) * count,
        bytes=(enc.HEADER + enc.TAIL * count + (enc.HEADER + enc.TAIL) * len(enc.SUBSET))
        * enc.DEPTH
        * 2,
        source={
            **enc.source(),
            **{m.__name__: digest(Path(m.__file__)) for m in (w, w.a, enc)},
            __name__: digest(Path(__file__)),
        },
        familiar=familiar,
    )
    return codec, rows, enc.Tokens(h, tails, panel, receipt)


def checked(ck, plan, pin):
    if TOKENS.is_symlink() or digest(TOKENS) != pin:
        raise ValueError("Expected sealed token plan")
    data = prepare(ck, plan, full=False)
    if data[-1].plan != json.loads(TOKENS.read_bytes()):
        raise ValueError("Unexpected prompt inventory")
    return data
