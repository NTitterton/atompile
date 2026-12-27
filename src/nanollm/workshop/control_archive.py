"""Portable designer controls with all replies, losing moves and verification receipts."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import archive, game, league, package
from nanollm.rival import evaluation as ev

from . import control_panels as panels
from . import designer_control as control
from . import evidence, experience, fixed_gears, study

NAME = "designer-control"
DEST = Path("artifacts/experiments") / NAME
CARD = Path("cards/designer-control.md")
REPORT = Path("reports/designer-control-dataset.json")
AUDIT = Path("reports/designer-control-audit.json")


def inputs():
    files = {
        "designer-control.json": control.CONFIG,
        "repair-training.json": study.CONFIG,
        "rivals.json": game.CONFIG,
        "selection.json": panels.SEAL,
        "results.json": panels.OUT,
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    for name in control.settings()["inputs"]:
        files[name + ".json"] = control.REPORTS / (name + ".json")
    for arm in control.ARMS:
        files[arm + ".json"] = control.output(arm)
    return files


def sources():
    return {name: digest(path) for name, path in inputs().items()}


def scripts():
    return {
        m.__name__: digest(Path(m.__file__))
        for m in (control, panels, experience, evidence, archive, package, fixed_gears)
    }


def inventory():
    """Only the first round needs receipts from the original league."""
    for arm in (*control.ARMS, "reference"):
        if arm != "reference":
            yield arm, "origin.json", False
            yield arm, "summary.json", False
        n = 1 if arm == "reference" else control.settings()["search"]["rounds"]
        for step in range(int(arm == "frozen"), n):
            for suffix in (*control.DATA, "commit.json"):
                yield arm, f"round-{step:03}/{suffix}", False


def folders(root, reference):
    return dict(reference=reference, **{arm: root / arm for arm in control.ARMS})


def label(table, arm):
    """Never mix the scripted diagnosis with a 120B prediction."""
    names = table["id"].to_pylist()
    if arm not in control.ARMS or not all(s.startswith("league.") for s in names):
        raise ValueError("Missing search identity")
    ids = pa.array([arm + s[len("league") :] for s in names])
    result = table.set_column(0, "id", ids).append_column("arm", pa.array([arm] * len(table)))
    if "correct_diagnosis" in result.column_names and arm != "frozen":
        result = result.set_column(
            result.column_names.index("correct_diagnosis"),
            "correct_diagnosis",
            pa.nulls(len(result), type=pa.bool_()),
        )
    return result


def training(root, reference):
    by_kind = defaultdict(list)

    def collect(arm):
        def commit(step, context):
            if arm == "frozen" and step == 0:
                return
            for name, rows in experience.tables(context).items():
                by_kind[name].append(label(rows, arm))

        return commit

    for arm in control.ARMS:
        result = control.run(arm, root, reference, emit=collect(arm))
        compare_lock(panels.source(arm), result)
    for name, frames in by_kind.items():
        table = pa.concat_tables(frames)
        if name == "launches" and len(table) != control.settings()["search"]["new_launches"]:
            raise ValueError("Duplicate or missing simulated starts")
        yield name, "train", table
    yield "receipts", "train", evidence.collect(folders(root, reference), inventory())


def stages(split):
    if split == "validation":
        return ("validation",)
    if split == "test":
        return panels.PANELS
    raise ValueError("Use validation or test")


def panels_data(root, sha):
    folder = root / "panels"
    book = panels.locked(folder, sha)
    result = panels.measure(folder, sha)
    compare_lock(control.read(panels.OUT), result)
    for split, budget in (("validation", "selection_launches"), ("test", "test_launches")):
        united = defaultdict(list)
        for stage in stages(split):
            spec = panels.validation() if split == "validation" else panels.panel(stage, book)
            for k, records in fixed_gears.placements(root, spec).items():
                united[k].extend(records)
        if (
            len(united["measurements"]) != result[budget]
            or 4 * len(united["panels"]) != result[budget]
        ):
            raise ValueError("Different launch budget on a held-out panel")
        for k in fixed_gears.TABLES:
            yield k, split, archive.rows_to_table(k, united[k])


def prepare(dest, root, reference, sha):
    if not sha or sha != digest(panels.SEAL):
        raise ValueError("Supply the published selection digest")
    pkg = Package(dest, link_large=False)
    for k, src in inputs().items():
        pkg.add(src, "provenance/" + k)
    for tables in (training(root, reference), panels_data(root, sha)):
        for name, split, table in tables:
            package.store(pkg, name, split, split, table)
            print(name, split, len(table), flush=True)
    pkg.finish(
        CARD, "AtomPile Designer Controls", "decisions", {k: turn_live.CAD[k] for k in joint.KEYS}
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        selection=sha,
        package=digest(Path(__file__)),
        scripts=scripts(),
        card=digest(CARD),
        sources=sources(),
        original=control.settings()["parents"],
        counts=dict(pkg.totals),
    )


def table(db, name, split):
    return pa.Table.from_batches(list(db.batches(name, split)))


def recover_runs(db, root):
    for split in ("validation", "test"):
        schedule = (
            (stage, i)
            for stage in stages(split)
            for i in range(game.settings()[stage]["installations"])
        )
        for (stage, i), row in zip(
            schedule, table(db, "evaluations", split).to_pylist(), strict=True
        ):
            record = archive.restore(row, fixed_gears.key(stage, i))
            league.store(ev.record_path(root / "panels" / stage, i), record)


def audit(folder, sha, dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Use a new directory to replay the measurements")
    integrity.verify(folder, sha256=sha)
    if any(digest(folder / "provenance" / k) != pin for k, pin in sources().items()):
        raise ValueError("Different inputs or comparison outcome")
    db = Snapshot(folder, sha256=sha)
    root = dest / "search"
    reference = dest / "shared"
    evidence.restore(table(db, "receipts", "train"), folders(root, reference), inventory())
    recover_runs(db, root)
    pin = digest(panels.SEAL)
    counts = defaultdict(dict)
    for tables in (training(root, reference), panels_data(root, pin)):
        for k, split, expected in tables:
            if not package.equivalent(k, expected, table(db, k, split)):
                raise ValueError(f"Different {k} records in {split}")
            counts[k][split] = len(expected)
    if dict(counts) != db.counts:
        raise ValueError("Unexpected tables in the archive")
    return dict(
        dataset=sha,
        selection=pin,
        counts=dict(counts),
        package=digest(Path(__file__)),
        reports=sources(),
    )
