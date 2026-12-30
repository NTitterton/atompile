"""Build one self-contained archive from the six exchange games and their flexible tests."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import exchange_loads as h
from . import response_archive as previous

p, db, trial = h.p, h.db, h.trial
archive = previous.archive
NAME = db.NAME
FOLDER = Path("artifacts/experiments/exchange-loads")
CARD = Path("cards/exchange-loads.md")
RECEIPT = Path("reports/exchange-loads-dataset.json")
PROOF = Path("reports/exchange-loads-audit.json")


def sources():
    return {
        **{"rules-" + v.name: v for v in (trial.SPEC, trial.g.SPEC, p.p.C / "sector-flex.json")},
        **{
            v.name: v
            for v in (
                trial.SELECT,
                trial.PLAN,
                trial.REPORT,
                trial.g.PLAN,
                h.games.j.DECISIONS,
                h.games.j.FIT,
                h.games.j.REPORTS["test"],
                p.p.R / "sector-flex.json",
                p.p.R / "rim-recovery.json",
                Path("sources/catalog.json"),
                Path("sources/objects.csv"),
                Path("third_party/Diamond_Machine_Parts.LICENSE"),
            )
        },
    }


def details():
    modules = (
        db,
        db.menus,
        db.game,
        db.game.choices,
        db.game.t,
        db.game.a,
        db.game.game,
        db.rim,
        db.rim.e,
        db.rim.e.gear_states,
        db.rim.e.free_states,
        db.rim.e.gear_bodies,
        db.game.flex,
        db.game.returns,
        h,
        h.games,
        p,
        p.p,
        trial,
        archive,
        previous.earlier,
        package,
        turn_live,
    )
    return dict(
        protocol=trial.PIN,
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        scripts={m.__name__: digest(Path(m.__file__)) for m in modules},
        raw={v.name: digest(v) for v in (trial.RAW, trial.g.INVENTORY, h.games.j.LOGITS)},
    )


def prepare(dest, root):
    ctx = h.context()
    base = root.resolve(strict=True)
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in h.tables(ctx):
        package.store(pkg, name, split, split, table)
    series, records = h.series(ctx, base)
    edits = pa.Table.from_pylist(records, schema=h.EDITS)
    package.store(pkg, "edits", "test", "test", edits)
    for name, table in zip(("trials", "readings"), p.measurements(series), strict=True):
        package.store(pkg, name, db.STUDY, db.STUDY, table)
    for i, run in enumerate(series):
        states = pa.Table.from_pylist(list(run.states(base)), schema=p.p.STATES)
        if len(states) != run.trial["saved"]:
            raise ValueError("Changed endpoint count")
        if len(states):
            package.store(pkg, "states", db.STUDY, f"direct-{i:03d}", states)
        print("stored", i + 1, len(series), run.trial["id"], len(states), flush=True)
    pkg.finish(
        CARD, "AtomPile Exchange Loads", "trials", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    sha = digest(dest / "manifest.json")
    view = db.evidence(dest, sha256=sha)
    if view.counts != pkg.totals:
        raise ValueError("Wrong table coverage")
    return dict(
        **integrity.verify(dest, sha256=sha), counts=view.counts, card=digest(CARD), **details()
    )


def inspect(dbset, ctx):
    for name, split, t in h.tables(ctx):
        previous.earlier.same(dbset, name, split, t)
    series, records = h.series(ctx)
    for name, table in zip(("trials", "readings"), p.measurements(series), strict=True):
        previous.earlier.same(dbset, name, db.STUDY, table)
    for row, original in zip(db.rows(dbset, "edits", "test"), records, strict=True):
        if row | {"partial": []} != original:
            raise ValueError("Different partial state hashes or edit")
    result = db.grade(dbset)
    if any(ctx[2][k] != v for k, v in result.items()):
        raise ValueError("Replayed trial votes or scores changed")
    return result


def checked(dbset):
    stock = db.menus.Stock.read(dbset)
    games = {v["id"]: v for v in db.rows(dbset, "games", "test")}
    for parent in games.values():
        stock.rebuild(parent)
    partial = total = atom_count = 0
    edits = {v["trial"]: v for v in db.rows(dbset, "edits", "test")}
    unique = set()
    for trial_item in db.trials(dbset):
        uid = trial_item["id"]
        if uid in edits:
            row = edits[uid]
            stock.rebuild(games[row["id"]], row["move"])
            for _, array in db.partial_states(trial_item, row):
                atom_count += len(array)
                partial += 1
        for sample in db.points(dbset, trial_item, stock=stock):
            total += 1
            atom_count += len(sample.data)
            unique.add(sample.record["state_sha256"])
    if total != dbset.counts["states"][db.STUDY]:
        raise ValueError("Missing atomic states")
    return dict(states=total, atom_records=atom_count, unique_states=len(unique), partial=partial)


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Wrong source files")
    view = db.evidence(folder, sha256=sha)
    result = inspect(view, h.context())
    return dict(
        dataset=sha, counts=view.counts, primary=result["primary"], **checked(view), **details()
    )
