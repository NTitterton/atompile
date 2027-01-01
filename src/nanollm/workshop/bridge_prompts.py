"""Two blank decisions per compatible pair containing a removal. Training and test share this basis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from atompile import bridge_game as a
from atompile.fetch import digest
from atompile.inspection_training import mark

from . import rebuild_fit as common
from . import shim_prefix as prefix

b = a.tb
AT = (297, 300)
USED = 301
WIDTH = 384
MICRO = 4
PER = 384

LABELS = ("AB", "0123")
ASK = (" Preference\n", " Weak axis=")
TEXT = """Two edits inside a carbon gear. Goal at 1070 pN nm is 20000 to 40000 microdegrees on every signed load.
Parent twists in microdegrees by axis, sectors, plus and minus
0 04 {a[0]:05d} {a[1]:05d}
1 15 {a[2]:05d} {a[3]:05d}
2 26 {a[4]:05d} {a[5]:05d}
3 37 {a[6]:05d} {a[7]:05d}
Each row gives signed carbon count, angle in degrees, radius and height in tenths of an angstrom, signed energy change and four twist changes in ppm. Negative carbon means remove, positive means restore. Positive twist change means softer.
{first}
{second}
Extra twist change from using both together in ppm
{pair}
Should a design include both edits? A favors, B avoids. Also name the weakest axis 0 to 3."""


def rounded(x):
    return min(999999, max(-999999, b.closest(int(x), 100)))


def vector(values):
    return " ".join(f"{rounded(x):+07d}" for x in values)


def marker(path, term):
    side, sites, a, r, z, u = path
    return f"{side * len(sites):+03d} {a:03d} {r:03d} {z:+04d} {side * u:+07d} " + vector(term)


def prompts(note):
    f = note["features"]
    single, pair = b.arrays(note)
    readings = [round(1000 * f["angles_mdeg"][axis + s]) for axis in b.AXES for s in ("+", "-")]
    paths = [marker(t, z) for t, z in zip(f["chains"], single, strict=True)]
    return [
        TEXT.format(a=readings, first=paths[i], second=paths[j], pair=vector(pair[i, j]))
        for i, j in a.markers(f)
    ]


def encode(codec, prompt, *, exhaustive):
    text = codec.render(prompt)
    ids = codec.encode(text)
    if len(ids) != 296:
        raise ValueError("Changed bridge header")
    for marker, options, pos in zip(ASK, LABELS, AT, strict=True):
        text += marker
        ids.extend(codec.encode(marker))
        if len(ids) != pos + 1 or codec.encode(text) != ids:
            raise ValueError("Changed marker boundary")
        if exhaustive and any(
            codec.encode(text + key) != ids + [codec.single(key)] for key in options
        ):
            raise ValueError("Answer merges with prompt")
    if len(ids) != USED:
        raise ValueError("Different bridge prompt size")
    return ids + [codec.pad] * (WIDTH - USED)


def source():
    return {
        **{k.__name__: digest(Path(k.__file__)) for k in (a, b, common, prefix, common.text)},
        __name__: digest(Path(__file__)),
    }


def partition():
    return [slice(i, min(a.CONTEXTS, i + PER)) for i in range(0, a.CONTEXTS, PER)]


def padded(texts):
    if len(texts) != a.ACTIVE or any(not isinstance(x, str) or not x for x in texts):
        raise ValueError("Expected all active interactions")
    return texts + texts[: a.CONTEXTS - a.ACTIVE]


def batch(codec, texts, *, exhaustive=False):
    vocab = [codec.single(k) for k in prefix.WORDS]
    n = len(texts)
    size = n * WIDTH * prefix.DEPTH * 2
    if (
        not 0 < n <= PER
        or n % a.BATCH
        or size > prefix.LIMIT
        or WIDTH != prefix.WIDTH
        or tuple(prefix.WORDS) != tuple("ABCDEF01234567")
        or len(set(vocab)) != 14
        or codec.pad in vocab
    ):
        raise ValueError("Wrong bridge shape or vocabulary")
    ids = np.asarray([encode(codec, t, exhaustive=exhaustive) for t in texts], np.int64)
    positions = np.tile(np.array(AT, np.int64), (n, 1))
    description = dict(
        rows=n,
        width=WIDTH,
        used=USED,
        tokens=n * USED,
        queries=len(AT),
        prompts=b.stamp(texts),
        inputs=mark(ids),
        positions=mark(positions),
        vocabulary=vocab,
        bytes=size,
    )
    return prefix.Inputs(torch.from_numpy(ids), torch.from_numpy(positions), description)


def chunks(codec, tokenizer, note, *, exhaustive=False, reverse=False):
    texts = padded(prompts(note))
    parts = partition()
    src = source()
    for i in range(len(parts))[:: -1 if reverse else 1]:
        section = parts[i]
        inputs = batch(codec, texts[section], exhaustive=exhaustive)
        m = min(section.stop, a.ACTIVE) - section.start
        plan = dict(
            protocol=a.PIN,
            mode="pairs",
            part=i,
            active=m,
            microbatch=MICRO,
            final_batch=a.BATCH,
            revision=codec.revision,
            tokenizer=tokenizer,
            tokens=inputs.description,
            source=src,
        )
        yield i, inputs, plan


def tokenize(ck, interactions, *, reverse=False):
    a.settings()
    note = b.locked(interactions)
    codec, tokenizer = common.encoder(ck)
    cases = prompts(note)
    groups = {}
    for i, _, info in chunks(codec, tokenizer, note, reverse=reverse, exhaustive=True):
        groups[str(i)] = info
        print("pair prompts", i, info["active"], info["tokens"]["inputs"], flush=True)
    return dict(
        version="bridge-tokens-1",
        protocol=a.PIN,
        interactions=interactions,
        groups=groups,
        distinct=len(set(cases)),
        prompts=b.stamp(cases),
        markers=b.stamp(a.markers(note["features"])),
    )
