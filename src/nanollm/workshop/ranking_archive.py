"""Pack the ranking games, raw model scores and solved carbon spring responses."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import ranking_archive as table
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import ranking_loads as v
from . import sector_archive as sa

k, a, c = v.k, v.a, v.c
NAME = "edit-ranking"
CARD = Path("cards/edit-ranking.md")
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/edit-ranking-dataset.json")
PROOF = Path("reports/edit-ranking-audit.json")
TEXT, INT = sa.TEXT, sa.INT
GAMES = pa.schema(
    [f for f in sa.GAMES if f.name != "relabelled"]
    + [pa.field("order", pa.list_(INT, 6)), *(pa.field(u, pa.list_(TEXT, 6)) for u in c.rank.VIEWS)]
)
COEFFICIENTS = pa.schema(dict(method=TEXT, weights=pa.list_(pa.float64())))
DECISIONS = pa.schema(
    dict(
        id=TEXT,
        view=TEXT,
        player=TEXT,
        physical=INT,
        symbol=TEXT,
        carbon_sha256=TEXT,
        logits=pa.list_(pa.float32()),
    )
)


def sources():
    fixed = {
        name: path
        for name, path in sa.sources().items()
        if path not in (a.CHOICES, a.TEST, a.REPORT)
    }
    return {
        **fixed,
        **{p.name: p for p in (k.SPEC, k.NOMINATED, k.PLAN, k.FIT, k.DECISIONS, k.MEASURES)},
        "results.json": k.REPORT,
    }


def details():
    scripts = (
        table,
        table.results,
        table.st,
        c,
        c.game,
        c.rank,
        a,
        k,
        v,
        k.q,
        sa,
        sa.archive,
        turn_live,
        package,
    )
    return dict(
        protocol=k.PIN,
        menus=v.MENUS,
        counts=table.COUNTS,
        package=digest(Path(__file__)),
        scripts={m.__name__: digest(Path(m.__file__)) for m in scripts},
        sources={key: digest(p) for key, p in sources().items()},
        raw={
            p.name: digest(p)
            for p in (k.q.MOVES, a.measurements("train"), k.HISTORY, k.OFFERS, k.RECORDS, v.LOGITS)
        },
    )


def info(row, sample, split):
    x = a.validate(row, sample)
    bits = c.game.outcomes(x)
    obs = c.game.observe(row)
    item = {key: value for key, value in row.items() if key not in ("rejections", "original_A2")}
    item.update(
        rejections_json=k.c.encode(row["rejections"]).decode(),
        split=split,
        stiffness_A2=x.tolist(),
        passed=bits.tolist(),
        score=c.game.score(bits).tolist(),
        prompt=c.game.prompt(obs),
        order=c.rank.ordering(obs),
        **{u: c.rank.questions(obs, u) for u in c.rank.VIEWS},
    )
    table.validate(item, split)
    if recover(item) != row:
        raise ValueError("Missing menu fields")
    return item


def recover(row):
    fields = (
        "rejections_json",
        "split",
        "stiffness_A2",
        "passed",
        "score",
        "prompt",
        "order",
        *c.rank.VIEWS,
    )
    item = {k: v for k, v in row.items() if k not in fields}
    item["rejections"] = json.loads(row["rejections_json"])
    if row["split"] == "test":
        item["original_A2"] = item["spring_A2"]
    return item


def decisions(menus, doc, data):
    out = []
    for i, menu in enumerate(menus):
        for view, key in table.LINEUP:
            attack = key in c.TESTERS
            control = view == "rule"
            choices = doc["controls"] if control else doc["views"][view]["choices"]
            j = choices[key][i]
            logits = None if control else np.asarray(data[view][key][i]).reshape(-1).tolist()
            item = dict(
                id=menu["id"],
                view=view,
                player=key,
                physical=j,
                symbol=(c.game.SECTORS if attack else c.game.LETTERS)[j],
                carbon_sha256=None if attack else menu["options"][j]["carbon_sha256"],
                logits=logits,
            )
            if table.decision(item, menu, view, key) != (
                j,
                None if control else data[view][key][i],
            ):
                raise ValueError("Changed prediction record")
            out.append(item)
    return pa.Table.from_pylist(out, schema=DECISIONS)


def blocks(menus, samples, split):
    records = [info(row, s, split) for row, s in zip(menus, samples, strict=True)]
    points = [
        dict(id=sample["id"], choice=label, **pt)
        for sample in samples
        for label, pt in zip(("parent", *c.game.LETTERS), sample["points"], strict=True)
    ]
    yield "games", split, pa.Table.from_pylist(records, schema=GAMES)
    yield "measurements", split, pa.Table.from_pylist(points, schema=sa.MEASUREMENTS)


def datasets():
    test, fit, doc, data = v.sealed(digest(k.DECISIONS))
    v.regressions(fit)
    v.load(digest(k.DECISIONS), test)
    training = a.menus("train")
    yield "rotors", "geometry", sa.archive.rotors().slice(0, 3)
    yield from blocks(training, a.load("train", training), "train")
    yield (
        "coefficients",
        "train",
        pa.Table.from_pylist(
            [dict(method=m, weights=fit[m]) for m in ("ridge", "ordinal")], schema=COEFFICIENTS
        ),
    )
    yield from blocks(test, k.q.read(k.RECORDS), "test")
    yield "decisions", "test", decisions(test, doc, data)


def prepare(dest):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, t in datasets():
        package.store(pkg, name, split, split, t)
        print(name, split, len(t), flush=True)
    if pkg.totals != table.COUNTS:
        raise ValueError("Different inventory")
    pkg.finish(CARD, "AtomPile Edit Ranking", "games", {i: turn_live.CAD[i] for i in ("S8", "H16")})
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
    )


def restore(db, split, stock):
    examples = list(table.games(db, split))
    records = []
    seen = set()
    count = 0
    iterator = iter(table.rows(db, "measurements", split))
    for i, row in enumerate(examples):
        points = []
        for j, label in enumerate(("parent", *c.game.LETTERS)):
            measurement = next(iterator, None)
            if measurement is None or (measurement.pop("id"), measurement.pop("choice")) != (
                row["id"],
                label,
            ):
                raise ValueError("Different solution order")
            if row["stiffness_A2"][j] != measurement["stiffness_A2"]:
                raise ValueError("Changed response")
            pin = measurement["carbon_sha256"]
            if pin not in seen:
                stock.rebuild(row, None if j == 0 else label)
                seen.add(pin)
            count += 1
            points.append(measurement)
        records.append(dict(id=row["id"], points=points))
        if (i + 1) % 128 == 0:
            print("reconstructed", split, i + 1, flush=True)
    if next(iterator, None) is not None:
        raise ValueError("Unused measurement")
    menus = [recover(r) for r in examples]
    if split == "train":
        receipt = k.read(a.TRAIN)
        if a.receipt(split, receipt["seal"], menus, records) != receipt or menus != a.menus(
            "train"
        ):
            raise ValueError("Different training data")
    elif v.receipt(digest(k.DECISIONS), menus, records) != k.read(k.MEASURES) or k.report(
        menus
    ) != k.read(k.PLAN):
        raise ValueError("Different evaluation data")
    return examples, seen, count


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(
            digest(folder / "provenance" / key) != digest(path) for key, path in sources().items()
        ):
            raise ValueError("Different provenance")
    db = table.evidence(folder, sha256=sha)
    for name, split, t in datasets():
        actual = pa.Table.from_batches(list(db.batches(name, split)))
        if not actual.equals(t):
            raise ValueError("Different " + name)
        print("matched", name, split, len(actual), flush=True)
    stock = table.Stock.read(db)
    training, prior, n = restore(db, "train", stock)
    test, current, m = restore(db, "test", stock)
    if current & prior:
        raise ValueError("Training drawing reused")
    weights = table.read_coefficients(db, training)
    doc, data = table.decisions(test, table.rows(db, "decisions", "test"), weights)
    old = k.read(k.DECISIONS)
    if any(doc[key] != old[key] for key in doc) or k.q.fingerprint(data) != old["payload"]:
        raise ValueError("Different decision archive")
    grades = table.results.grades(test, [q["stiffness_A2"] for q in test], weights, doc, data)
    result = k.read(k.REPORT)
    if (
        any(result[key] != value for key, value in grades.items())
        or result["choices"] != digest(k.DECISIONS)
        or result["test"] != digest(k.MEASURES)
    ):
        raise ValueError("Different comparison")
    return dict(
        **details(),
        dataset=sha,
        drawings=n + m,
        unique=len(prior | current),
        result=k.q.fingerprint(grades),
    )
