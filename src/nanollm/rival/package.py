"""Export the Rivals training and validation history, then recover it from portable tables."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from atompile import integrity
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.workshop import examples

from . import (
    archive,
    checkpoint,
    drawings,
    endurance,
    evaluation,
    game,
    label_report,
    league,
    program,
    results,
    targets,
)

DATA = "rivals"
MODEL = "rival-policies"
FILES = integrity.head_files(checkpoint.FORMAT)
ROOT = Path("artifacts/experiments")
RECEIPT = Path("reports/rivals-dataset.json")
CHECK = Path("reports/rivals-audit.json")


def read(path):
    return json.loads(path.read_bytes())


def lineage(training):
    cfg = game.settings()["training"]
    starts = {str(s): read(training / str(s) / "supervised/report.json") for s in cfg["seeds"]}
    runs = {
        evaluation.key(arm, s): read(training / str(s) / arm / "run.json")
        for s, arm in examples.units()
    }
    return dict(starts=starts, runs=runs)


def recovered_training(db, training):
    """Only write known seed and policy paths. Never use a filename from a table."""
    source = read(db.root / "provenance/lineage.json")
    book = read(db.root / "provenance/candidates.json")
    cfg = game.settings()["training"]
    for s in cfg["seeds"]:
        path = training / str(s) / "supervised" / "report.json"
        league.ensure(path, source["starts"][str(s)], verify=False)
    histories = {
        s: iter(rows(db, "transcripts", s))
        for s in ("train", "validation")
        if s in db.counts["transcripts"]
    }
    for seed, arm in examples.units():
        name = evaluation.key(arm, seed)
        _, folder = league.locations(training, seed, arm)
        league.ensure(folder / "run.json", source["runs"][name], verify=False)
        league.ensure(folder / "report.json", book["training"][name], verify=False)
        for i in range(cfg["rounds"]):
            data = archive.restore(next(histories[examples.split(seed)]), f"{seed}.{arm}.{i:03}")
            league.store(folder / f"round-{i:03}.json.gz", data)
    for t in histories.values():
        if next(t, None) is not None:
            raise ValueError("Unexpected extra training transcript")


def rows(db, name, split):
    for batch in db.batches(name, split, batch_size=16):
        yield from batch.to_pylist()


def recovered_evaluation(db, target):
    for stage in evaluation.STAGES:
        entries = rows(db, "evaluations", stage)
        for i in range(game.settings()[stage]["installations"]):
            payload = archive.restore(next(entries), f"{stage}.{i:04}")
            league.store(evaluation.record_path(target / stage, i), payload)
        if next(entries, None) is not None:
            raise ValueError("Additional installation data")


def stored_tables(root, book, selections):
    for name, table in drawings.geometry().items():
        yield name, "train", "parts", table
    for i, (seed, arm) in enumerate(examples.units()):
        note, tables = archive.training(root / "training", seed, arm)
        tables.update(label_report.tables(root, seed, arm))
        for name, table in tables.items():
            yield name, note["split"], f"{i:02}-{seed}-{arm}", table
    for stage in evaluation.STAGES:
        _, tables = archive.deployment(root, stage, book, selections)
        for name, table in tables.items():
            yield name, stage, stage, table


def labels():
    return dict(
        format="rivals-data-v1",
        game=game.PIN,
        conditions=list(archive.CASES),
        axes=[list(z) for z in program.domains()],
        fields=list(program.FIELDS),
        diagnoses=list(program.FAULTS),
        split={str(s): examples.split(s) for s in game.settings()["training"]["seeds"]},
    )


def proofs(root, book, selections, analysis):
    # Restore the original CPU training and test calculations from recorded measurements.
    if evaluation.catalog(root / "training") != book:
        raise ValueError("Different finalists")
    compare_lock(selections, evaluation.selection(book, root))
    compare_lock(analysis, results.result(root, book, selections))


def store(pkg, name, split, part, table):
    path = pkg.path.parent / f"{name}-{part}.parquet"
    pq.write_table(table, path, compression="zstd", compression_level=6, row_group_size=16384)
    pkg.table(name, split, path, rows=len(table))


def inputs():
    return {
        "rivals.json": game.CONFIG,
        "rivals-targets.json": targets.PLAN,
        "label-audit.json": targets.REPORT,
        "selection.json": evaluation.SELECTION,
        "candidates.json": evaluation.CANDIDATES,
        "results.json": results.REPORT,
        "robust.json": turn_live.RECIPES,
        "joint-design.json": joint.CONFIG,
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def data_stage(dest, root):
    book = read(evaluation.CANDIDATES)
    selections = read(evaluation.SELECTION)
    proofs(root, book, selections, read(results.REPORT))
    compare_lock(read(targets.REPORT), label_report.result(root))
    pkg = Package(dest, link_large=False)
    for name, path in inputs().items():
        pkg.add(path, "provenance/" + name)
    for name, doc in (("lineage.json", lineage(root / "training")), ("layout.json", labels())):
        path = dest.parent / name
        atomic_json(path, doc)
        pkg.add(path, "provenance/" + name)
    for name, split, part, table in stored_tables(root, book, selections):
        store(pkg, name, split, part, table)
        if name in ("decisions", "panels"):
            print(split, part, len(table), flush=True)
    pkg.finish(
        Path("cards/rivals.md"),
        "AtomPile Rivals",
        "decisions",
        {k: turn_live.CAD[k] for k in joint.KEYS},
    )
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        counts=dict(pkg.totals),
        layout=digest(dest / "provenance/layout.json"),
    )


def model_stage(dest, root):
    checkpoint.export(dest, root / "training")
    for key, src in (
        ("README.md", Path("cards/rival-policies.md")),
        ("settings.json", game.CONFIG),
        ("selection.json", evaluation.SELECTION),
        ("results.json", results.REPORT),
    ):
        (dest / key).write_bytes(src.read_bytes())
    files = {
        k: dict(sha256=digest(dest / k), bytes=(dest / k).stat().st_size) for k in sorted(FILES)
    }
    atomic_json(dest / "manifest.json", dict(experiment=checkpoint.FORMAT, files=files))
    return integrity.verify(dest, sha256=digest(dest / "manifest.json"))


def prepare(dest, root):
    if (dest / DATA).exists() or (dest / MODEL).exists():
        raise ValueError("Choose a new destination")
    dataset = data_stage(dest / DATA, root)
    policies = model_stage(dest / MODEL, root)
    return dict(
        dataset=dataset,
        policies=policies,
        sources={k: digest(p) for k, p in inputs().items()},
        cards={k: digest(Path("cards") / (k + ".md")) for k in (DATA, MODEL)},
        scripts={
            Path(f).name: digest(Path(f))
            for f in (
                __file__,
                archive.__file__,
                checkpoint.__file__,
                drawings.__file__,
                endurance.__file__,
                examples.__file__,
                program.__file__,
            )
        },
    )


def equivalent(name, expected, stored):
    if expected.equals(stored):
        return True
    # Atom generation and continuous checks use the math library of the host.
    # Compare only the derived floating measurements with a roundoff allowance.
    if name not in (
        "rotors",
        "sites",
        "replies",
        "panels",
        "measurements",
        "launches",
        "targets",
        "target_launches",
        "decisions",
    ):
        return False
    if len(expected) != len(stored) or expected.schema != stored.schema:
        return False
    from numpy import allclose

    for k in expected.column_names:
        left = expected[k]
        right = stored[k]
        if left.equals(right):
            continue
        if pa.types.is_floating(left.type):
            if not left.is_null().equals(right.is_null()) or not allclose(
                left.to_numpy(), right.to_numpy(), rtol=1e-10, atol=1e-11, equal_nan=True
            ):
                return False
        elif k == "features" and name == "rotors":
            if not allclose(left.to_pylist(), right.to_pylist(), rtol=1e-10, atol=1e-11):
                return False
        else:
            return False
    return True


def recover(folder, dest, *, data_sha, model_sha):
    """Read the two public releases, restore the original run layout and verify every row."""
    data = folder / DATA
    model = folder / MODEL
    integrity.verify(data, sha256=data_sha)
    if integrity.verify(model, sha256=model_sha).get("experiment") != checkpoint.FORMAT:
        raise ValueError("Different model release")
    db = Snapshot(data, sha256=data_sha)
    origin = data / "provenance"
    if (
        read(origin / "layout.json") != labels()
        or digest(origin / "rivals.json") != game.PIN
        or digest(model / "settings.json") != game.PIN
        or any(
            digest(model / name) != digest(origin / name)
            for name in ("selection.json", "results.json")
        )
    ):
        raise ValueError("Incompatible weights and data")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Recovery requires a new directory")
    dest.mkdir(parents=True)
    spec = checkpoint.recover(model, dest / "training")
    recovered_training(db, dest / "training")
    label_report.recover(db, dest)
    if digest(origin / "rivals-targets.json") != targets.PIN:
        raise ValueError("Unexpected teacher label plan")
    compare_lock(read(origin / "label-audit.json"), label_report.result(dest))
    recovered_evaluation(db, dest)
    book = read(origin / "candidates.json")
    selections = read(origin / "selection.json")
    analysis = read(origin / "results.json")
    proofs(dest, book, selections, analysis)
    counts = Counter()
    order = {}
    for name, split, part, expected in stored_tables(dest, book, selections):
        location = f"data/{name}/{split}/{name}-{part}.parquet"
        if location not in db.files:
            raise ValueError("Missing public table")
        arr = pq.ParquetFile(data / location)
        with arr as reader:
            observed = reader.read()
        if not equivalent(name, expected, observed):
            raise ValueError(f"Different records in {name}/{split}/{part}")
        counts[name] += len(observed)
        order[location] = digest(data / location)
    if set(order) != {k for k in db.files if k.startswith("data/")} or dict(counts) != {
        k: sum(s.values()) for k, s in db.counts.items()
    }:
        raise ValueError("Missing tables or outcomes")
    return dict(
        dataset=db.sha256,
        model=model_sha,
        weights=spec["weights"],
        tables=fingerprint(order),
        counts=dict(counts),
        selection=digest(origin / "selection.json"),
        analysis=digest(origin / "results.json"),
        primary=analysis["primary"],
    )
