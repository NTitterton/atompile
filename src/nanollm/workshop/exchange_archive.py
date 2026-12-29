"""Preserve individual carbon chains, legal trades, response panels and submissions."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import exchange_tables as db
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import exchange_players as players
from . import sector_archive as sa

j, t, api = players.j, db.t, db.api
g = j.g
NAME = db.NAME
CARD = Path("cards/open-exchange.md")
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/open-exchange-dataset.json")
PROOF = Path("reports/open-exchange-audit.json")
RESULT = Path("reports/open-exchange.json")
GRADES = Path("reports/exchange-grades.json.gz")
TEXT, INT, LONG, FLOAT = sa.TEXT, sa.INT, sa.LONG, sa.FLOAT
CHAIN = pa.struct(
    dict(
        sign=pa.int8(),
        sites=pa.list_(LONG),
        azimuth_deg=INT,
        radius_dA=INT,
        z_dA=INT,
        estimate_ppm=LONG,
    )
)
GAMES = pa.schema(
    [
        *list(sa.GAMES)[:10],
        pa.field("moves", INT),
        pa.field("chains", pa.list_(CHAIN)),
        pa.field("pairs", pa.list_(pa.list_(INT, 2))),
        pa.field("screen", TEXT),
        pa.field("original", TEXT),
        pa.field("reverse", TEXT),
    ]
)
GAINS = pa.list_(pa.list_(pa.int64(), 16))
MEASUREMENTS = pa.schema(dict(id=TEXT, parent=TEXT, details_json=TEXT, gains_ppm=GAINS))
COEFFICIENTS = pa.schema(
    dict(
        intercept=FLOAT,
        center=pa.list_(FLOAT, 18),
        scale=pa.list_(FLOAT, 18),
        slopes=pa.list_(FLOAT, 18),
    )
)
ANSWER = pa.struct(dict(view=TEXT, player=TEXT, action=INT, scores=pa.list_(pa.float32())))
DECISIONS = pa.schema(dict(id=TEXT, submissions=pa.list_(ANSWER)))


def read(path):
    return json.loads(path.read_bytes())


def sources():
    paths = (
        g.SPEC,
        g.q.RULES,
        Path("configs/material-swaps.json"),
        Path("configs/shims.json"),
        g.q.PLAN,
        Path("reports/ranking-menus.json"),
        g.PLAN,
        *j.REPORTS.values(),
        players.enc.RECEIPT,
        j.FIT,
        j.DECISIONS,
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
    )
    return {p.name: p for p in paths} | {"results.json": RESULT}


def details():
    scripts = (
        db,
        db.c,
        db.prompts,
        db.strategy,
        db.results,
        t,
        api,
        players,
        g,
        j,
        j.f,
        sa,
        sa.archive,
        db.sector_tables,
        turn_live,
        package,
    )
    return dict(
        protocol=api.SPEC,
        choices=digest(j.DECISIONS),
        counts=db.COUNTS,
        package=digest(Path(__file__)),
        scripts={m.__name__: digest(Path(m.__file__)) for m in scripts},
        sources={k: digest(p) for k, p in sources().items()},
        raw={p.name: digest(p) for p in (g.q.MOVES, g.RANKED, g.INVENTORY, j.LOGITS, GRADES)},
    )


def game(parent, r, split):
    if parent["id"] != r["id"] or parent["carbon_sha256"] != r["parent"]:
        raise ValueError("Wrong starting carbon inventory")
    row = {k: parent[k] for k in GAMES.names[:10] if k != "split"}
    row.update(
        split=split,
        moves=len(r["pairs"]),
        chains=[dict(zip(db.FIELDS, ch, strict=True)) for ch in r["chains"]],
        pairs=r["pairs"],
        screen=r["screen"],
    )
    for view in t.VIEWS:
        row[view] = "".join(db.prompts.prompt(r, view)) if row["pairs"] else None
    if db.validate(row, split) != r:
        raise ValueError("Unexpected inventory")
    return row


def pack_gains(records, arrays):
    if len(records) != len(arrays) or not records:
        raise ValueError("Missing measurements")
    ptr = np.cumsum([0] + [len(x) for x in arrays], dtype=np.int32)
    flat = np.concatenate(arrays, axis=0)
    if flat.dtype != np.int64 or flat.shape != (ptr[-1], 16):
        raise ValueError("Unexpected gain array")
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(flat.reshape(-1)), 16)
    chunk = pa.ListArray.from_arrays(pa.array(ptr), vectors)
    prefix = [pa.array([r[name] for r in records], type=TEXT) for name in MEASUREMENTS.names[:3]]
    return pa.Table.from_arrays([*prefix, chunk], schema=MEASUREMENTS)


def measurements(root, split, all_rows, choices):
    meta, tasks = j.requests(split, digest(g.PLAN), choices)
    tag = g.q.fingerprint(meta)
    result, arrays = j.collect(tasks, tag, root, split, True)
    if dict(**meta, **result) != read(j.REPORTS[split]):
        raise ValueError("Changed physical measurements")
    checked = iter(zip(tasks, arrays, strict=True))
    records = []
    matrices = []
    for r in all_rows:
        info = None
        values = np.empty((0, 16), np.int64)
        if r["pairs"]:
            (_, expected, settings), original = next(checked)
            if r != expected:
                raise ValueError("Changed drawing order")
            raw = j.raw_file(j.filename(root, split, "record", r))
            d, values = j.decode(raw, tag, r, settings)
            if not np.array_equal(values, original):
                raise ValueError("Changed measurements on second read")
            info = api.canonical(d).decode()
        records.append(dict(id=r["id"], parent=r["parent"], details_json=info))
        matrices.append(values)
    if next(checked, None) is not None:
        raise ValueError("Additional physical record")
    return pack_gains(records, matrices)


def decisions(all_rows, note, raw):
    chunks = []
    answers = note["answers"]
    i = 0
    for r in all_rows:
        items = []
        if r["pairs"]:
            if note["ids"][i] != r["id"]:
                raise ValueError("Different drawing for submission")
            for view, key in db.LINEUP:
                role = "testers" if key in t.TESTERS else "designers"
                rule = view == "rule"
                seq = answers["controls"] if rule else answers[view][role]
                items.append(
                    dict(
                        view=view,
                        player=key,
                        action=seq[key][i],
                        scores=None if rule else raw[view][key][i],
                    )
                )
            i += 1
        chunks.append(dict(id=r["id"], submissions=items))
    if i != len(note["ids"]):
        raise ValueError("Unexpected decisions")
    return pa.Table.from_pylist(chunks, schema=DECISIONS)


def datasets(root):
    pin = digest(j.DECISIONS)
    note, raw, _, _ = players.locked(pin)
    old = g.originals()
    all_rows = g.q.read(g.INVENTORY, limit=g.LIMIT)
    yield "rotors", "geometry", sa.archive.rotors().slice(0, 3)
    for split in db.SIZES:
        roster = all_rows[split]
        entries = [game(p, r, split) for p, r in zip(old[split], roster, strict=True)]
        yield "games", split, pa.Table.from_pylist(entries, schema=GAMES)
        yield (
            "measurements",
            split,
            measurements(root, split, roster, pin if split == "test" else None),
        )
    yield "decisions", "test", decisions(all_rows["test"], note, raw)
    yield "coefficients", "train", pa.Table.from_pylist([note["linear"]], schema=COEFFICIENTS)


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in datasets(root):
        package.store(pkg, name, split, split, table)
        print(name, split, len(table), flush=True)
    if pkg.totals != db.COUNTS:
        raise ValueError("Different exchange counts")
    pkg.finish(
        CARD, "AtomPile Open Exchange", "games", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
    )


def identity(r, meta, gains, tag, settings, record):
    data = j.encode(tag, meta, gains)
    if (
        hashlib.sha256(data).hexdigest() != record["sha256"]
        or record["id"] != r["id"]
        or record["moves"] != len(gains)
        or len(meta["rebuilt"]) != record["rebuilt"]
        or len(meta["failed"]) != record["unresolved"]
    ):
        raise ValueError("Changed force record")
    j.decode(data, tag, r, settings)


def restore(tables, split, stock, parents, inventory, pin):
    meta, tasks = j.requests(split, digest(g.PLAN), pin)
    tag = g.q.fingerprint(meta)
    report = read(j.REPORTS[split])
    if any(report[k] != v for k, v in meta.items()):
        raise ValueError("Wrong force inputs")
    pending = iter(zip(tasks, report["rows"], strict=True))
    complete = []
    matrices = []
    shapes = 0
    for p, r, (entry, info, values) in zip(
        parents, inventory, db.measured(tables, split), strict=True
    ):
        if entry != game(p, r, split):
            raise ValueError("Unexpected table fields")
        stock.rebuild(entry)
        shapes += 1
        complete.append(entry)
        if values is not None:
            (_, expected, settings), index = next(pending)
            if r != expected:
                raise ValueError("Different physical task")
            identity(r, info, values, tag, settings, index)
            checks = {0, len(values) - 1}
            if split == "test":
                checks.update(settings["required"])
                checks.update(t.best(values))
            for move in sorted(checks):
                stock.rebuild(entry, move)
            shapes += len(checks)
            matrices.append(values)
        if len(complete) % 128 == 0:
            print("recovered", split, len(complete), shapes, flush=True)
    if next(pending, None) is not None:
        raise ValueError("Unused measurements")
    return complete, matrices, shapes


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(p) for k, p in sources().items()):
            raise ValueError("Unexpected provenance")
    tables = db.evidence(folder, sha256=sha)
    rotors = pa.Table.from_batches(list(tables.batches("rotors", "geometry")))
    if not rotors.equals(sa.archive.rotors().slice(0, 3)):
        raise ValueError("Wrong stock")
    stock = db.Stock.read(tables)
    old = g.originals()
    inventories = g.q.read(g.INVENTORY, limit=g.LIMIT)
    lock = digest(j.DECISIONS)
    note, raw, original, _ = players.locked(lock)
    train, y, n = restore(tables, "train", stock, old["train"], inventories["train"], None)
    test, z, m = restore(tables, "test", stock, old["test"], inventories["test"], lock)
    weights = db.coefficients(tables)
    estimate = db.strategy.linear([db.inventory(r) for r in train if r["moves"]], y)
    if estimate != weights:
        raise ValueError("Changed linear fit")
    cases, info, scores, attacks = db.recover(test, db.rows(tables, "decisions", "test"), weights)
    if (
        any(note[k] != v for k, v in info.items())
        or api.canonical(scores) != api.canonical(raw)
        or [r for _, r in cases] != [r for _, r in original]
    ):
        raise ValueError("Different saved decisions")
    data = api.canonical([[r["id"], a.tolist()] for (_, r), a in zip(cases, z, strict=True)])
    with gzip.open(GRADES, "rb") as stream:
        if len(data) > 39_000_000 or data != stream.read(39_000_001):
            raise ValueError("Changed public response table")
    report = read(RESULT)
    final = db.results.report(cases, z, test, info["answers"], attacks)
    if (
        any(report[k] != v for k, v in final.items())
        or report["choices"] != lock
        or report["observations"] != digest(j.REPORTS["test"])
        or report["raw"] != hashlib.sha256(data).hexdigest()
        or report["inventory"] != digest(g.PLAN)
        or report["protocol"] != api.SPEC
    ):
        raise ValueError("Changed scores or inputs")
    return dict(
        **details(),
        dataset=sha,
        rebuilt=n + m,
        values=sum(x.size for x in y + z),
        logits=info["diagnostics"]["scores"],
        result=api.fingerprint(final),
    )
