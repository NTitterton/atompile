"""Portable on-policy decisions, losing edits, paired trials and their replay evidence."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from atompile import integrity
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.tournament import fingerprint
from nanollm.rival import archive, drawings, game, package, program, repair, repair_results, session

from . import assess, compare, evaluations, evidence, experience, publication, study, traces

NAME = "repairs"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/repairs.md")
RECEIPT = Path("reports/repairs-dataset.json")
PROOF = Path("reports/repairs-audit.json")
REPORT = Path("reports/repairs.json")
SEAL = Path("reports/repairs-selection.json")


def read(path):
    return json.loads(path.read_bytes())


def labels():
    return dict(
        format="atompile-repairs-v1",
        game=game.PIN,
        training=study.PIN,
        comparison=repair.PIN,
        conditions=list(archive.CASES),
        fields=list(program.FIELDS),
        legal=[list(axis) for axis in program.domains()],
        diagnoses=list(program.FAULTS),
        fixed=list(assess.names()),
        controls=list(repair.plan()["arms"]),
        duty=game.settings()["duty"],
        tolerance=game.settings()["tolerance"],
    )


def inputs():
    return {
        "rivals.json": game.CONFIG,
        "joint-design.json": joint.CONFIG,
        "robust.json": turn_live.RECIPES,
        "repair-training.json": study.CONFIG,
        "repairs.json": repair.CONFIG,
        "selection.json": assess.SEAL,
        "results.json": compare.REPORT,
        "controls-selection.json": SEAL,
        "controls-results.json": REPORT,
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def validate(source, root, other, sha, control_sha):
    """Recompute control decisions and both bootstrap analyses from stored measurements."""
    path = source / "selection.json"
    fixed = assess.locked(path, sha)
    controls = source / "controls-selection.json"
    comparison = repair_results.locked(controls, control_sha)
    models = fixed["models"]
    sft = root / "supervised"
    online = root / "league"
    imitation = read(sft / "supervised.json")
    if (
        digest(sft / "supervised.json") != models["supervised"]
        or digest(sft / "recipe.json") != imitation["recipe"]
        or digest(online / "league.json") != models["updates"]
    ):
        raise ValueError("Different training or evaluation source")
    publication.verify_training(models, imitation, read(online / "league.json"))
    repair_results.measure(
        other, controls, control_sha, source / "controls-results.json", verify=True
    )
    compare.measure(
        root / "evaluation",
        models,
        path,
        sha,
        other,
        controls,
        control_sha,
        source / "results.json",
        verify=True,
    )
    return fixed, comparison


def series(root, other, sha, control_sha, fixed, controls):
    for name, table in drawings.geometry().items():
        yield name, "train", "parts", table
    for step, tables in experience.trajectory(root / "league", fixed["models"]):
        for name, table in tables.items():
            yield name, "train", f"{step:03}", table
    for part, tables in evaluations.tables(
        root / "evaluation", other, sha, control_sha, fixed, controls
    ):
        for name, table in tables.items():
            yield name, "test", part, table


def check_counts(counts):
    rows = assess.cfg()["sessions"] * len(assess.names()) + repair.size() * len(
        repair.plan()["arms"]
    )
    deployed = (rows + repair.size()) * len(repair.plan()["test"]["panels"])
    game_cfg = study.settings()["league"]
    choices = game_cfg["lanes"] * game_cfg["rounds"]
    n = game_cfg["children"]
    expected = {
        "train": dict(
            decisions=choices,
            replies=choices * n,
            offers=choices * game_cfg["offers"],
            launches=choices * 4 * (1 + n),
            rotors=88,
            sites=705616,
            bonds=1066064,
        ),
        "test": dict(
            sessions=rows,
            edits=rows * session.LIMIT,
            attempts=4 * rows * (session.LIMIT + 1),
            deployed=deployed,
            trials=deployed * 4,
        ),
    }
    actual = {k: v for k, v in counts.items() if k != "receipts"}
    if (
        actual != {key: {split: v} for split, group in expected.items() for key, v in group.items()}
        or set(counts["receipts"]) != {"train", "test"}
        or counts["receipts"]["train"] != 4 + 4 * game_cfg["rounds"]
        or counts["receipts"]["test"] < 1
    ):
        raise ValueError("Missing game, action, evaluation or physical records")


def prepare(dest, root, other, sha, control_sha):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh destination")
    origin, _ = assess.preparation(root, load=False)
    if assess.locked(assess.SEAL, sha)["models"] != origin:
        raise ValueError("Data must refer to the trained checkpoints")
    pkg = Package(dest, link_large=False)
    for key, path in inputs().items():
        pkg.add(path, "provenance/" + key)
    meta = dest.parent / "layout.json"
    atomic_json(meta, labels())
    pkg.add(meta, "provenance/layout.json")
    fixed, controls = validate(dest / "provenance", root, other, sha, control_sha)
    raw = evidence.gather(root, other)
    trained = pc.equal(raw["study"], "fit")
    for split, mask in (("train", trained), ("test", pc.invert(trained))):
        package.store(pkg, "receipts", split, split, raw.filter(mask))
    for name, split, part, table in series(root, other, sha, control_sha, fixed, controls):
        package.store(pkg, name, split, part, table)
        if name in ("decisions", "sessions"):
            print(split, part, len(table), flush=True)
    check_counts(pkg.totals)
    pkg.finish(CARD, "AtomPile Repairs", "decisions", {k: turn_live.CAD[k] for k in joint.KEYS})
    sha256 = digest(dest / "manifest.json")
    return dict(
        dataset=integrity.verify(dest, sha256=sha256),
        counts=dict(pkg.totals),
        models=origin,
        sources={k: digest(p) for k, p in inputs().items()},
        card=digest(CARD),
        package=digest(Path(__file__)),
        scripts=study.identity(
            [program, session, traces, assess, experience, evaluations, evidence]
        ),
    )


def recover(folder, dest, sha256):
    integrity.verify(folder, sha256=sha256)
    db = Snapshot(folder, sha256=sha256)
    check_counts(db.counts)
    src = folder / "provenance"
    if read(src / "layout.json") != labels() or any(
        digest(src / file) != pin
        for file, pin in (
            ("rivals.json", game.PIN),
            ("robust.json", turn_live.TESTS),
            ("joint-design.json", joint.PIN),
            ("repair-training.json", study.PIN),
            ("repairs.json", repair.PIN),
        )
    ):
        raise ValueError("Changed repair protocols")
    dest.mkdir(parents=True, exist_ok=False)
    root, other = dest / "training", dest / "controls"
    parts = [
        pa.Table.from_batches(list(db.batches("receipts", split))) for split in ("train", "test")
    ]
    if not all(
        pc.all(pc.equal(pc.equal(v["study"], "fit"), i == 0)).as_py() for i, v in enumerate(parts)
    ):
        raise ValueError("Evidence references the wrong split")
    evidence.recover(pa.concat_tables(parts), root, other)
    sha = digest(src / "selection.json")
    control_sha = digest(src / "controls-selection.json")
    fixed, controls = validate(src, root, other, sha, control_sha)
    counts = Counter()
    sources = {}
    for name, split, part, expected in series(root, other, sha, control_sha, fixed, controls):
        key = f"data/{name}/{split}/{name}-{part}.parquet"
        if key in sources or key not in db.files:
            raise ValueError("Duplicate or absent comparison shard")
        with pq.ParquetFile(db.root / key) as p:
            table = p.read()
        if not package.equivalent(name, expected, table):
            raise ValueError(f"Recomputed rows differ for {key}")
        counts[name] += len(table)
        sources[key] = db.files[key]["sha256"]
    observed = evidence.gather(root, other)
    if not observed.equals(pa.concat_tables(parts)):
        raise ValueError("Different byte records after recovery")
    for split in ("train", "test"):
        key = f"data/receipts/{split}/receipts-{split}.parquet"
        sources[key] = db.files[key]["sha256"]
    counts["receipts"] = len(observed)
    if set(sources) != {k for k in db.files if k.startswith("data/")} or counts != {
        k: sum(v.values()) for k, v in db.counts.items()
    }:
        raise ValueError("Unexpected files or counts in repair archive")
    return dict(
        dataset=sha256,
        tables=fingerprint(sources),
        selection=sha,
        controls=control_sha,
        models=fixed["models"],
        counts=dict(counts),
    )
