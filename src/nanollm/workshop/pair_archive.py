"""Reconstruct every Pair Trial neighborhood from the companion signed grids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import pair_tables as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import combination_archive as parent
from . import pair_trial_results as grade

p, b, d = grade.players, grade.b, grade.data
g, m, w, a = api.g, api.m, parent.w, b.a
NAME = "pair-trial"
CARD = Path("cards/pair-trial.md")
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/pair-trial-dataset.json")
PROOF = Path("reports/pair-trial-audit.json")
TRIALS = pa.schema(
    dict(
        id=w.INT,
        action=w.INT,
        start=w.INT,
        code=w.INT,
        word=w.TEXT,
        physical=w.INT,
        illegal=pa.bool_(),
        additive=pa.list_(w.LONG, 8),
        measured=pa.list_(w.LONG, 8),
        missed=w.EIGHT,
        clipped=w.EIGHT,
    )
)
CHECKS = pa.schema(dict(id=w.INT, exceptions=pa.list_(pa.list_(w.INT, 4)), sha256=w.TEXT))
DECISIONS = w.DECISIONS.append(pa.field("action", w.INT))
GAMES = pa.schema(
    [
        *(f for f in parent.QUESTIONS if f.name not in ("physical", "ranked")),
        pa.field("prompt", w.TEXT),
        pa.field("incumbent", w.INT),
        pa.field("word", w.TEXT),
        pa.field("cost", pa.list_(w.LONG, 8)),
    ]
)


def sources():
    common = parent.sources()
    common["combination-scores.json"] = common.pop("results.json")
    paths = (parent.RECEIPT, d.RULES, d.TRAIN, p.f.query.TOKENS, p.f.REPORT, p.PICKS)
    return {**common, **{path.name: path for path in paths}, "results.json": grade.OUT}


def details():
    return dict(
        protocol=d.PIN,
        counts=api.COUNTS,
        package=digest(Path(__file__)),
        choices=digest(p.PICKS),
        training=digest(d.TRAIN),
        scripts=a.modules(
            api,
            api.score,
            m,
            g,
            api.q,
            g.c,
            m.a,
            api.source,
            api.source.w,
            grade,
            p,
            p.f,
            p.f.query,
            d,
            parent,
            w,
            b,
            package,
            turn_live,
        ),
        sources={k: digest(v) for k, v in sources().items()},
        raw={v.name: digest(v) for v in (p.LOGITS, grade.DETAIL, b.PROBES, b.TRAINING)},
    )


def committed():
    result = b.sweep.verify_file(grade.OUT, digest(grade.OUT))
    note = b.sweep.verify_file(p.PICKS, digest(p.PICKS))
    _, plan = p.sealed(note["models"])
    test = b.restore(grade.DETAIL)
    if (
        result["choices"] != digest(p.PICKS)
        or result["logits"] != digest(p.LOGITS)
        or note["payload"] != result["logits"]
        or result["dataset"] != d.settings()["dataset"]
        or result["models"] != plan["models"]
        or result["training"] != plan["training"]
        or any(note[k] != v for k, v in plan.items())
        or result["raw"] != digest(grade.DETAIL)
        or result["protocol"] != d.PIN
        or len(test) != m.N
    ):
        raise ValueError("Different choices or stored results")
    return result, note["picks"], m.unpack(p.load()), test


def checked(db, part, blocked, picks, records):
    buf, checks = [], []
    train = np.empty(d.SHAPE, dtype=np.int64) if part == "train" else None
    expected = api.COUNTS["games"][part]
    for i, prompt, values in d.measurements(db, part, False):
        if train is not None:
            train[i] = values[0][api.K :]
        elif api.score.measure(i, prompt, values, picks) != records[i]:
            raise ValueError("Different test neighborhood")
        buf.extend(api.answers(i, prompt, blocked, values))
        checks.append(api.proof(i, *values))
        if len(buf) >= api.W * 48 or i + 1 == expected:
            yield "trials", part, f"{part}-{i:04d}", pa.Table.from_pylist(buf, schema=TRIALS)
            buf = []
    if len(checks) != expected or buf:
        raise ValueError("Incomplete traversal")
    if train is not None:
        receipt = b.sweep.verify_file(d.TRAIN, digest(d.TRAIN))
        if receipt["training"] != d.stamp(train):
            raise ValueError("Different training table")
    yield "checks", part, part, pa.Table.from_pylist(checks, schema=CHECKS)


def tables(root, manifest):
    pin = b.sweep.verify_file(parent.RECEIPT, digest(parent.RECEIPT))["sha256"]
    if pin != manifest or manifest != d.settings()["dataset"]:
        raise ValueError("Wrong companion manifest")
    db = api.source.evidence(root, sha256=manifest)
    _, picks, raw, records = committed()
    blocked = api.source.w.exclusions(db)
    for name, part, items in w.geometry():
        yield name, part, part, items
    for part in api.q.game.PARTS:
        prompts = [api.question(part, i, p, blocked) for i, p in enumerate(d.feedback(part))]
        yield "games", part, part, pa.Table.from_pylist(prompts, schema=GAMES)
        yield from checked(db, part, blocked, picks, records)
    yield (
        "decisions",
        "test",
        "test",
        pa.Table.from_pylist(list(api.submissions(picks, raw)), schema=DECISIONS),
    )


def prepare(dest, root, manifest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, part, tag, items in tables(root, manifest):
        package.store(pkg, name, part, tag, items)
        print(name, part, tag, len(items), flush=True)
    if pkg.totals != api.COUNTS:
        raise ValueError("Incomplete Pair Trial inventory")
    pkg.finish(CARD, "AtomPile Pair Trial", "games", {k: turn_live.CAD[k] for k in ("S8", "H16")})
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
        companion=manifest,
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different data provenance")
    db = api.evidence(folder, sha256=sha)
    result, picks, raw, records = committed()
    for name, part, items in w.geometry():
        if not pa.Table.from_batches(list(db.batches(name, part))).equals(items):
            raise ValueError("Different geometry")
    blocked = api.source.w.exclusions(db)
    series = {part: list(api.rounds(db, part, blocked)) for part in api.q.game.PARTS}
    for part, items in series.items():
        if [r.probe.pack() for r in items] != [p.pack() for p in d.feedback(part)]:
            raise ValueError("Different measurements")
    train, test = series["train"], series["test"]
    observed = np.stack([r.outcomes[0][api.K :] for r in train])
    expected = b.sweep.verify_file(d.TRAIN, digest(d.TRAIN))
    info = d.describe(observed, [v.probe for v in train], blocked)
    for j, key in enumerate(("invalid", "missed", "clipped"), start=1):
        total = np.stack([v.outcomes[j] for v in train])
        info[key] = [int(total[:, : api.K].sum()), int(total[:, api.K :].sum())]
    if any(expected[k] != v for k, v in info.items()):
        raise ValueError("Different training outcomes")
    choices, rates, ratings = api.decisions(db, test, blocked, api.library(train, blocked))
    saved = [api.score.measure(v.index, v.probe, v.outcomes, choices) for v in test]
    if (
        choices != picks
        or m.pack(ratings) != m.pack(raw)
        or saved != records
        or api.score.grade(saved, [v.probe for v in test], blocked, choices, rates)
        != result["results"]
    ):
        raise ValueError("Tables did not reproduce the full study")
    return dict(
        dataset=sha,
        **details(),
        logits=picks["logits"],
        comparisons=len(test) * len(api.score.METHODS),
        verified={k: api.W * len(v) for k, v in series.items()},
    )
