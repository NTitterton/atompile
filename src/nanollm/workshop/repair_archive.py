"""Publish all 49 measured follow-ups for each one-tooth question.

Reconstruct every outcome once more from the companion angle tables. The
small repair edition can subsequently be read on its own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import repair_tables as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import combination_archive as parent
from . import one_tooth_measure as grade

p, b, g, q = grade.players, grade.b, api.g, api.q
f, a, w = p.f, b.a, parent.w
NAME = "one-tooth"
CARD = Path("cards/one-tooth.md")
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/one-tooth-dataset.json")
PROOF = Path("reports/one-tooth-audit.json")
REPAIRS = pa.schema(
    dict(
        id=w.INT,
        action=w.INT,
        word=w.TEXT,
        tooth=w.INT,
        rank=w.INT,
        visible=pa.bool_(),
        illegal=pa.bool_(),
        additive=pa.list_(w.LONG, 8),
        measured=pa.list_(w.LONG, 8),
        missed=w.EIGHT,
        clipped=w.EIGHT,
        best=pa.bool_(),
    )
)
DECISIONS = w.DECISIONS.append(pa.field("action", w.INT))


def sources():
    common = parent.sources()
    common["combination-scores.json"] = common.pop("results.json")
    paths = (parent.RECEIPT, f.labels.RULES, f.labels.TRAIN, *f.REPORTS.values(), p.PICKS)
    return {**common, **{path.name: path for path in paths}, "results.json": grade.OUT}


def details():
    return dict(
        protocol=f.labels.PIN,
        counts=api.COUNTS,
        package=digest(Path(__file__)),
        choices=digest(p.PICKS),
        training=digest(f.labels.TRAIN),
        scripts=a.modules(
            api,
            api.score,
            api.act,
            api.source,
            api.source.w,
            g,
            q,
            q.c,
            api.act.pc,
            api.act.a,
            grade,
            p,
            f,
            f.labels,
            parent,
            w,
            b,
            package,
            turn_live,
        ),
        sources={k: digest(v) for k, v in sources().items()},
        raw={
            v.name: digest(v) for v in (f.labels.RAW, p.LOGITS, grade.DETAIL, b.PROBES, b.TRAINING)
        },
    )


def committed():
    study = b.sweep.verify_file(grade.OUT, digest(grade.OUT))
    key = digest(p.PICKS)
    seal = digest(b.OBS)
    expected, obs, picks, probs = grade.locked(
        key, seal, [digest(parent.PLAYS[k]) for k in q.ORDERS]
    )
    data = b.restore(grade.DETAIL)
    rules = b.t.excluded()
    if study != dict(
        **expected,
        raw=digest(grade.DETAIL),
        results=api.score.grade(data, obs, rules, picks, probs),
    ):
        raise ValueError("Different game grades")
    _, training, _ = f.labels.training(digest(f.labels.TRAIN))
    return (
        study,
        dict(train=b.observations("train", digest(b.REPORT)), test=obs),
        picks,
        p.load(),
        training,
        data,
    )


def submissions(mode, picks, raw):
    if mode not in g.MODES:
        raise ValueError("Unknown model")
    items = []
    for i in range(api.act.N):
        for name in api.act.pc.PLAYERS:
            key = mode + "/" + name
            a = key in api.act.TESTERS
            items.append(
                dict(
                    id=i,
                    player=name,
                    word=None if a else picks["designs"][key][i],
                    action=None if a else picks["actions"][key][i],
                    load_index=picks["testers"][key][i] if a else None,
                    logits=raw[key][i],
                )
            )
    return pa.Table.from_pylist(items, schema=DECISIONS)


def checked(db, part, feedback, blocked, train, test):
    # Recheck signed readings in the public companion, including every training candidate.
    src = api.source
    bands = src.bands(part)
    stride = 8
    for pos in range(0, src.SITES[part], stride):
        buf = []
        for site in range(pos, min(pos + stride, src.SITES[part])):
            tables = (
                [src.w.panel(db, part, site)] if part == "train" else list(src.phases(db, site))
            )
            windows = [api.c.windows(t.sums()) for t in tables]
            for j in range(bands):
                i = site * bands + j
                obs = feedback[i]
                _, y, banned, missed, clipped = g.response(obs, blocked, tables, j, windows)
                if part == "train":
                    if not np.array_equal(y, train[i]):
                        raise ValueError("Changed training outcome")
                elif test[i] != dict(
                    id=i,
                    costs=y.tolist(),
                    illegal=banned.tolist(),
                    missed=missed.tolist(),
                    clipped=clipped.tolist(),
                ):
                    raise ValueError("Changed measured costs or failures")
                buf.extend(api.answer_rows(i, obs, blocked, y, missed, clipped))
        yield f"{part}-{pos:03d}", pa.Table.from_pylist(buf, schema=REPAIRS)


def tables(root, manifest):
    pin = b.sweep.verify_file(parent.RECEIPT, digest(parent.RECEIPT))["sha256"]
    if pin != manifest:
        raise ValueError("Use the recorded Tooth Combinations snapshot")
    db = api.source.evidence(root, sha256=manifest)
    _, obs, picks, raw, train, test = committed()
    blocked = api.source.w.exclusions(db)
    if blocked != b.t.excluded():
        raise ValueError("Wrong imbalance controls")
    for name, part, items in w.geometry():
        yield name, part, part, items
    for part in q.game.PARTS:
        if [x.pack() for x in obs[part]] != [x.pack() for x in api.source.questions(db, part)]:
            raise ValueError("Different observations")
        yield "games", part, part, parent.questions(part, obs[part])
        for tag, batch in checked(db, part, obs[part], blocked, train, test):
            yield "repairs", part, tag, batch
    for mode in g.MODES:
        yield "decisions", mode, mode, submissions(mode, picks, raw)


def prepare(dest, root, manifest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, part, tag, data in tables(root, manifest):
        package.store(pkg, name, part, tag, data)
        print(name, part, tag, len(data), flush=True)
    if pkg.totals != api.COUNTS:
        raise ValueError("Missing repairs or decisions")
    pkg.finish(CARD, "AtomPile One Tooth", "games", {k: turn_live.CAD[k] for k in ("S8", "H16")})
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
        companion=manifest,
    )


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(path) for k, path in sources().items()):
            raise ValueError("Unexpected study records")
    db = api.evidence(folder, sha256=sha)
    result, feedback, picks, raw, expected, records = committed()
    for name, part, items in w.geometry():
        if not pa.Table.from_batches(list(db.batches(name, part))).equals(items):
            raise ValueError("Different stock geometry")
    blocked = api.source.w.exclusions(db)
    series = {}
    for part in q.game.PARTS:
        series[part] = list(api.rounds(db, part, blocked))
        if [x.probe.pack() for x in series[part]] != [p.pack() for p in feedback[part]]:
            raise ValueError("Different measurements")
    old = series["train"]
    residuals = {
        k: sum(sum(sum(row) for row in u.record[k]) for u in old) for k in ("missed", "clipped")
    }
    original = b.sweep.verify_file(f.labels.TRAIN, digest(f.labels.TRAIN))
    if (
        not np.array_equal([x.record["costs"] for x in old], expected)
        or any(original[k] != v for k, v in residuals.items())
        or [x.record for x in series["test"]] != records
    ):
        raise ValueError("Different measured answers")
    neighbors = api.nearest(old)
    choices, rates, ratings = api.decisions(db, feedback["test"], blocked, neighbors)
    if (
        ratings != raw
        or choices != picks
        or api.score.grade(records, feedback["test"], blocked, choices, rates) != result["results"]
    ):
        raise ValueError("Archive did not reproduce decisions and scores")
    return dict(
        dataset=sha,
        **details(),
        logits=choices["logits"],
        comparisons=len(records) * len(api.score.METHODS),
        verified={k: 49 * len(v) for k, v in series.items()},
    )
