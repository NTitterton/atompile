"""Ship the fixed gear drawings, calibration requests and complete validation and test records."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.rival import archive, bench, drawings, endurance, game, league, package, results
from nanollm.rival import evaluation as ev

from . import permanent as study
from . import permanent_results as stats
from . import study as training

NAME = "fixed-gears"
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/fixed-gears-dataset.json")
PROOF = Path("reports/fixed-gears-audit.json")
CARD = Path("cards/fixed-gears.md")
TABLES = ("panels", "measurements", "evaluations")


def inputs():
    return {
        "permanent.json": study.CONFIG,
        "selection.json": study.SEAL,
        "results.json": stats.REPORT,
        "rivals-selection.json": ev.SELECTION,
        "repair-league.json": study.TRAINED,
        "repair-training.json": training.CONFIG,
        "rivals.json": game.CONFIG,
        "joint-design.json": joint.CONFIG,
        "robust.json": turn_live.RECIPES,
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def sources():
    return {key: digest(path) for key, path in inputs().items()}


def scripts():
    return {
        mod.__name__: digest(Path(mod.__file__))
        for mod in (study, stats, ev, results, archive, bench, drawings, package, endurance)
    }


def requests(book):
    zero = game.Installation(0, *[0.0] * 5)
    for role, program in book["deployments"].items():
        build = game.Build(*program)
        req = bench.brief(build, zero)
        if bench.request(req) != (build, zero):
            raise ValueError("Cannot convert to physical units")
        yield "requests/" + role + ".json", req


def cases(split):
    if split == "validation":
        return study.SEARCH
    if split == "test":
        return study.PANELS
    raise ValueError("No training trajectories in this collection")


def key(stage, i):
    return f"{stage}.{i:04}"


def folder(root, stage):
    return study.directory(root, stage) / study.mode(stage)


def placements(root, spec):
    study_plan, builds, installs = spec
    stage = study_plan["action"]
    mode = study.mode(stage)
    rows, stamp = endurance.read(study.directory(root, stage), mode, spec)
    labels = [[] for _ in builds]
    for name, indices in study_plan["groups"].items():
        for j, i in enumerate(indices):
            labels[i].append(name if stage in study.PANELS else f"{name}/{j}")
    if not all(labels):
        raise ValueError("A machine has no role")
    runs = []
    panel = []
    launch = []
    for i, (stress, records) in enumerate(zip(installs, rows, strict=True)):
        name = key(stage, i)
        runs.append(archive.record(name, league.restore(ev.record_path(folder(root, stage), i))))
        for n, (build, group) in enumerate(zip(builds, records, strict=True)):
            summary = game.report(group)
            panel.append(
                dict(
                    id=name,
                    index=i,
                    candidate=n,
                    build=asdict(build),
                    installation=asdict(stress),
                    labels=labels[n],
                    passed=summary["passed"],
                    mean_credit=summary["mean_credit"],
                    score=summary["grade"],
                )
            )
            launch.extend(archive.launches(name, n, build, stress, group, game.settings()[mode]))
    if fingerprint([r["sha256"] for r in runs]) != stamp["inputs"]:
        raise ValueError("Changed grouping")
    return dict(panels=panel, measurements=launch, evaluations=runs)


def tables(root, book, sha):
    # The report itself is an independent target for replay from the tables.
    report = stats.measure(root, study.SEAL, sha)
    compare_lock(package.read(stats.REPORT), report)
    for k, table in drawings.geometry().items():
        yield k, "train", table
    search = dict(nominate=study.first(), adjust=study.second(book["nominate"]))
    for split in ("validation", "test"):
        rows = defaultdict(list)
        for stage in cases(split):
            spec = search[stage] if split == "validation" else study.panel(stage, book)
            for k, entries in placements(root, spec).items():
                rows[k].extend(entries)
        expected = report["selection_launches" if split == "validation" else "test_launches"]
        if len(rows["measurements"]) != expected or 4 * len(rows["panels"]) != expected:
            raise ValueError("Inconsistent schedule or launch count")
        for name in TABLES:
            yield name, split, archive.rows_to_table(name, rows[name])


def prepare(dest, root, sha):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Use an unused output folder")
    book = study.locked(study.SEAL, sha)
    pkg = Package(dest, link_large=False)
    for k, p in inputs().items():
        pkg.add(p, "provenance/" + k)
    for name, req in requests(book):
        q = dest.parent / name
        atomic_json(q, req)
        pkg.add(q, name)
    for k, split, table in tables(root, book, sha):
        package.store(pkg, k, split, split, table)
        print(k, split, len(table), flush=True)
    pkg.finish(CARD, "AtomPile Fixed Gears", "panels", {k: turn_live.CAD[k] for k in joint.KEYS})
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        selection=sha,
        package=digest(Path(__file__)),
        scripts=scripts(),
        card=digest(CARD),
        sources=sources(),
        deployments=book["deployments"],
        counts=dict(pkg.totals),
    )


def recover(db, split, root):
    entries = (r for part in db.batches("evaluations", split) for r in part.to_pylist())
    # Derive all output paths from the schedule. Labels and filenames in the table
    # cannot choose a path outside the temporary audit folder.
    expected = (
        (s, i) for s in cases(split) for i in range(game.settings()[study.mode(s)]["installations"])
    )
    for (stage, i), row in zip(expected, entries, strict=True):
        data = archive.restore(row, key(stage, i))
        league.store(ev.record_path(folder(root, stage), i), data)


def audit(path, sha, root):
    integrity.verify(path, sha256=sha)
    if root.exists() or root.is_symlink():
        raise ValueError("Use a fresh replay root")
    if any(digest(path / "provenance" / k) != v for k, v in sources().items()):
        raise ValueError("Different settings, geometry or results")
    selection = digest(study.SEAL)
    book = study.locked(study.SEAL, selection)
    for name, brief in requests(book):
        if package.read(path / name) != brief:
            raise ValueError("Different nominal installation")
    db = Snapshot(path, sha256=sha)
    for split in ("validation", "test"):
        recover(db, split, root)
    verified = defaultdict(dict)
    for k, split, expected in tables(root, book, selection):
        stored = pa.Table.from_batches(list(db.batches(k, split)))
        if not package.equivalent(k, expected, stored):
            raise ValueError(f"Reconstruction failed for {k} {split}")
        verified[k][split] = len(expected)
    if dict(verified) != db.counts:
        raise ValueError("Unexpected contents")
    return dict(
        dataset=sha,
        selection=selection,
        counts=dict(verified),
        programs=len(book["deployments"]),
        package=digest(Path(__file__)),
    )
