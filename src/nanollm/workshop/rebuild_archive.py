"""AtomPile Rebuild. Keep reused measurements, new runs and repeats distinguishable."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from atompile import integrity, shim_game, shim_results
from atompile import rebuild_geometry as geometry
from atompile import rebuild_results as results
from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import archive, package

from . import evidence
from . import rebuild as r
from . import rebuild_inputs as inputs
from . import rebuild_report as grading
from . import shim_archive as sh
from . import tooth_rows as rows
from . import two_archive as two

NAME = "rebuild"
CARD = Path("cards/rebuild.md")
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/rebuild-dataset.json")
PROOF = Path("reports/rebuild-audit.json")
SPLITS = {"train": ("train",), "test": r.PANELS[1:]}
GRAPH = (("S8", 0), ("S8", 128), ("S8", 832), ("H16", 0), ("H16", 963))
TEXT, INT, FLOAT = pa.string(), pa.int16(), pa.float64()
ROTORS = pa.schema(
    [
        *sh.ROTORS,
        pa.field("rows", pa.list_(TEXT)),
        pa.field("retained", pa.list_(pa.int32())),
        pa.field("removed", pa.list_(pa.int32())),
        pa.field("caps", two.PAIR),
        pa.field("cap_length_angstrom", FLOAT),
    ]
)
BITS = pa.list_(pa.int8(), 8)
GAMES = pa.schema(
    dict(
        id=TEXT,
        stage=TEXT,
        source_id=TEXT,
        installation=archive.STRESS,
        machines=pa.list_(two.BUILD, 7),
        candidate=pa.list_(INT, 7),
        feedback=BITS,
        prompt=TEXT,
        passed=pa.list_(BITS, 7),
        score=pa.list_(FLOAT, 7),
        work=pa.list_(FLOAT, 7),
    )
)
DECISIONS = pa.schema(
    dict(
        id=TEXT,
        variant=TEXT,
        policy=TEXT,
        seed=pa.int32(),
        role=TEXT,
        action=INT,
        symbol=TEXT,
        installed=INT,
        candidate=INT,
        retry=pa.bool_(),
        logits=pa.list_(pa.float32()),
    )
)
MEASUREMENTS = pa.schema(
    [
        *two.MEASUREMENTS,
        pa.field("panel", TEXT),
        pa.field("source_id", TEXT),
        pa.field("source_candidate", INT),
    ]
)
COUNTS = dict(
    rotors=dict(geometry=5),
    games=dict(train=1408, test=848),
    decisions=dict(test=11520),
    measurements=dict(train=78680, test=47296),
    receipts=dict(train=1408, test=1232),
)
REUSED = 33624


def files():
    prior = sh.inputs()
    return {
        **{
            k: prior[k]
            for k in (
                "two-drives.json",
                "two-drive-verifier.json",
                "selection.json",
                "rivals.json",
                "robust.json",
                "joint-design.json",
                "catalog.json",
                "objects.csv",
                "Diamond_Machine_Parts.LICENSE",
            )
        },
        "shims.json": r.shims.CONFIG,
        "plan.json": r.CONFIG,
        "training.json": r.TRAIN,
        "fit.json": r.FIT,
        "opening.json": r.OPENING,
        "choices.json": r.CHOICES,
        "screen.json": r.SCREEN,
        "final.json": r.FINAL,
        "results.json": r.REPORT,
    }


def details():
    return dict(
        protocol=r.PIN,
        package=digest(Path(__file__)),
        counts=COUNTS,
        reused=REUSED,
        shims=r.settings()["manifest"],
        sources={k: digest(p) for k, p in files().items()},
        retention=digest(r.FINAL),
    )


def scripts():
    return {
        **grading.sources(),
        **{
            m.__name__: digest(Path(m.__file__))
            for m in (
                archive,
                package,
                evidence,
                two,
                sh,
                rows,
                rows.carve,
                r.study,
                r.shims,
                geometry,
                geometry.shim_lookup,
            )
        },
    }


def rotors():
    """Two uncut reference graphs and three finished variants in local coordinates."""
    out = []
    for side, mask in GRAPH:
        item = rows.variant(side, mask)
        part = item.part
        out.append(
            dict(
                rotor=side,
                teeth=part.teeth,
                source=turn_live.CAD[side],
                origin=part.origin,
                mask=mask,
                atomic_numbers=part.atoms.numbers.tolist(),
                positions_angstrom=part.atoms.xyz.tolist(),
                bond_index=part.bonds.tolist(),
                rows=list(item.recipe),
                retained=item.retained.tolist(),
                removed=item.removed.tolist(),
                caps=item.caps.tolist(),
                cap_length_angstrom=rows.carve.LENGTH,
            )
        )
    return pa.Table.from_pylist(out, schema=ROTORS)


def addresses(split):
    for panel in SPLITS[split]:
        for i in range(r.schedule(panel)["count"]):
            yield panel, r.directory(panel, i).name, False


def folders(split, root):
    return {panel: root / panel for panel in SPLITS[split]}


def prior_keys(games, training):
    """Map original physical candidates, including two letters for one build."""
    mapping = {}
    if len(games) != 1536 or len(training) != len(r.SOURCE_IDS):
        raise ValueError("Incomplete Shims training join")
    for s, site in zip(r.SOURCE_IDS, training, strict=True):
        original = games[s]
        if site["source_id"] != original["id"] or site["installation"] != original["installation"]:
            raise ValueError("Unmatched training installation")
        for j, k in enumerate(r.ORIGINAL):
            if any(site[f][j] != original[f][k] for f in ("machines", "passed", "score", "work")):
                raise ValueError("Original machine or outcomes changed")
            source = original["id"], original["candidate"][k]
            dest = site["id"], site["candidate"][j]
            if mapping.setdefault(source, dest) != dest:
                raise ValueError("Inconsistent duplicate candidate")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Two physical starts mapped to one candidate")
    return mapping


class Measurements:
    def __init__(self):
        self.pending = []
        self.batches = []
        self.keys = set()

    def add(self, v):
        key = tuple(v[k] for k in ("id", "candidate", "drive", "case"))
        if key in self.keys:
            raise ValueError("Duplicate start")
        self.keys.add(key)
        self.pending.append(v)
        if len(self.pending) >= 2048:
            self.flush()

    def flush(self):
        if self.pending:
            self.batches.extend(
                pa.Table.from_pylist(self.pending, schema=MEASUREMENTS).to_batches()
            )
            self.pending = []

    def existing(self, original, training):
        src = Snapshot(original, sha256=r.settings()["manifest"])
        games = list(shim_game.training(src.root, sha256=src.sha256))
        mapping = prior_keys(games, training)
        start = len(self.keys)
        for v in shim_results.rows(src, "measurements", "train"):
            source = v["id"], v["candidate"]
            if source in mapping:
                uid, idx = mapping[source]
                self.add(
                    dict(
                        v,
                        id=uid,
                        candidate=idx,
                        panel="shims",
                        source_id=source[0],
                        source_candidate=source[1],
                    )
                )
        if len(self.keys) - start != REUSED or len(mapping) * 8 != REUSED:
            raise ValueError("Incorrect number of reused starts")

    def emit(self, panel, i, site, records, _labels):
        stage = "screen" if panel == "opening" else panel
        uid = f"{stage}.{i:04d}"
        unique = list(dict.fromkeys(r.menu(site)))
        builds = dict.fromkeys(r.assigned(panel, site))
        for machine, pair in zip(builds, records, strict=True):
            j = unique.index(machine)
            for drive in rows.DRIVES:
                for k, (case, v) in enumerate(zip(site.trials(), pair[drive], strict=True)):
                    trial = two.measurement(uid, j, drive, k, machine, case, r.mode(panel), v)
                    self.add(dict(trial, panel=panel, source_id=None, source_candidate=None))

    def table(self, games):
        for row in games:
            for j in set(row["candidate"]):
                for d in rows.DRIVES:
                    for case in shim_game.CASES:
                        key = row["id"], j, d, case
                        if key not in self.keys:
                            raise ValueError("Missing or repeated physical result")
                        self.keys.remove(key)
        if self.keys:
            raise ValueError("Unexpected extra physical results")
        self.flush()
        return pa.Table.from_batches(self.batches, schema=MEASUREMENTS)


def all_tables(root, original):
    # Grade from the original record and stream the three panels into the measurement table.
    held = Measurements()
    result, training, panels, decisions = grading.measure(
        root, digest(r.FINAL), original=original, emit=held.emit
    )
    compare_lock(json.loads(r.REPORT.read_bytes()), result)
    yield "rotors", "geometry", rotors()
    for split, seq in SPLITS.items():
        if split == "train":
            m = Measurements()
            m.existing(original, training)
            games = training
        else:
            m = held
            games = [q for stage in results.STAGES for q in panels[stage]]
            yield "decisions", split, pa.Table.from_pylist(decisions, schema=DECISIONS)
        for panel in seq:
            if panel not in r.GRADES:
                inputs.readings(root, panel, emit=m.emit)
        yield "games", split, pa.Table.from_pylist(games, schema=GAMES)
        yield "measurements", split, m.table(games)
        yield "receipts", split, evidence.collect(folders(split, root), addresses(split))


def prepare(dest, root, original):
    pkg = Package(dest, link_large=True)
    for k, p in files().items():
        pkg.add(p, "provenance/" + k)
    for name, split, table in all_tables(root, original):
        package.store(pkg, name, split, split, table)
        print(name, split, len(table), flush=True)
    pkg.finish(CARD, "AtomPile Rebuild", "games", {k: turn_live.CAD[k] for k in joint.KEYS})
    if dict(pkg.totals) != COUNTS:
        raise ValueError("Different Rebuild table counts")
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        **details(),
        card=digest(CARD),
        scripts=scripts(),
    )


def check(folder, sha, dest, original):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Restore only into a fresh directory")
    integrity.verify(folder, sha256=sha)
    if any(digest(folder / "provenance" / k) != v for k, v in details()["sources"].items()):
        raise ValueError("Different decision chain")
    db = Snapshot(folder, sha256=sha)
    if db.counts != COUNTS:
        raise ValueError("Wrong table sizes")

    def read(name, split):
        return pa.Table.from_batches(list(db.batches(name, split)))

    for split in SPLITS:
        evidence.restore(read("receipts", split), folders(split, dest), addresses(split))
    for name, split, expected in all_tables(dest, original):
        saved = read(name, split)
        if name == "rotors":
            key = "positions_angstrom"
            if saved.schema != expected.schema or not saved.drop([key]).equals(
                expected.drop([key])
            ):
                raise ValueError("Changed graph or atom IDs")
            compare_lock(saved[key].to_pylist(), expected[key].to_pylist())
        elif not package.equivalent(name, expected, saved):
            raise ValueError("Changed table " + name + "/" + split)
        print("verified", name, split, len(expected), flush=True)
    panels, choices = results.read(db, verify_controls=True)
    locked = json.loads(r.REPORT.read_bytes())
    for k, v in results.report(panels, choices).items():
        compare_lock(locked[k], v)
    drawings = geometry.Drawings.from_tables(db)
    starts = {
        split: geometry.verify_starts(
            drawings,
            shim_results.rows(db, "games", split),
            shim_results.rows(db, "measurements", split),
        )
        for split in SPLITS
    }
    return dict(dataset=sha, starts=starts, **details())
