"""Release only the six new combinations and link them to Fixed Gears by installation."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa

from atompile import integrity
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import archive, league, package
from nanollm.rival import evaluation as ev
from nanollm.workshop import fixed_gears, permanent_results
from nanollm.workshop import mounting_changes as study
from nanollm.workshop import mounting_effects as analysis

NAME = "mounting-changes"
DEST = Path("artifacts/experiments") / NAME
CARD = Path("cards") / (NAME + ".md")
RECEIPT = Path("reports") / (NAME + "-dataset.json")
AUDIT = Path("reports") / (NAME + "-audit.json")


def sources():
    return {
        **fixed_gears.inputs(),
        "mounting-changes.json": study.CONFIG,
        "effects.json": analysis.REPORT,
        "fixed-gears-dataset.json": fixed_gears.RECEIPT,
    }


def code():
    return {
        Path(m.__file__).name: digest(Path(m.__file__))
        for m in (study, analysis, fixed_gears, permanent_results, archive, package)
    }


def tables(root, parent, pin):
    actual = analysis.measure(root, parent, pin)
    compare_lock(package.read(analysis.REPORT), actual)
    _, _, spec = study.specifications()
    rows = fixed_gears.placements(root, spec)
    counts = dict(
        evaluations=actual["installations"],
        panels=6 * actual["installations"],
        measurements=actual["additional"],
    )
    if {k: len(v) for k, v in rows.items()} != counts:
        raise ValueError("Incomplete set of mixed machines")
    for k, v in rows.items():
        yield k, archive.rows_to_table(k, v)


def prepare(folder, root, parent, pin):
    pkg = Package(folder, link_large=False)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    for name, table in tables(root, parent, pin):
        package.store(pkg, name, "test", "test", table)
    pkg.finish(
        CARD, "AtomPile Mounting Changes", "panels", {k: turn_live.CAD[k] for k in joint.KEYS}
    )
    return dict(
        **integrity.verify(folder, sha256=digest(folder / "manifest.json")),
        counts=dict(pkg.totals),
        parent=pin,
        scripts=code(),
        package=digest(Path(__file__)),
        card=digest(CARD),
        sources={k: digest(p) for k, p in sources().items()},
    )


def audit(folder, sha, parent, pin):
    integrity.verify(folder, sha256=sha)
    db = Snapshot(folder, sha256=sha)
    if any(digest(folder / "provenance" / k) != digest(p) for k, p in sources().items()):
        raise ValueError("Different settings, source or endpoints")

    def stored(k):
        return pa.Table.from_batches(list(db.batches(k, "test")))

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        count = study.settings()["installations"]
        for i, row in zip(range(count), stored("evaluations").to_pylist(), strict=True):
            record = archive.restore(row, fixed_gears.key("test", i))
            league.store(ev.record_path(root / "panels" / "test", i), record)
        verified = {}
        for k, expected in tables(root, parent, pin):
            if not package.equivalent(k, expected, stored(k)):
                raise ValueError("Different " + k + " values")
            verified[k] = dict(test=len(expected))
    if verified != db.counts:
        raise ValueError("Unexpected split or configuration")
    return dict(
        dataset=sha,
        parent=pin,
        counts=verified,
        package=digest(Path(__file__)),
        effects=digest(analysis.REPORT),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["build", "audit"])
    p.add_argument("--folder", type=Path, default=DEST)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--fixed", type=Path, default=fixed_gears.FOLDER)
    p.add_argument("--fixed-sha256", required=True)
    p.add_argument("--sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        if a.sha256 or a.verify or a.folder.exists() or a.folder.is_symlink() or RECEIPT.exists():
            p.error("Build into a new dataset directory and receipt")
        a.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            staging = Path(tmp) / NAME
            record = prepare(staging, a.root, a.fixed, a.fixed_sha256)
            staging.rename(a.folder)
        atomic_json(RECEIPT, record)
        print(record["sha256"])
    else:
        if not a.sha256:
            p.error("Supply the digest of the mounting archive")
        record = audit(a.folder, a.sha256, a.fixed, a.fixed_sha256)
        league.ensure(AUDIT, record, verify=a.verify)
        print(record["counts"])


if __name__ == "__main__":
    main()
