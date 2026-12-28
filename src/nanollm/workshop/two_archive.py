"""Two-drive tables with an editable atom graph and a replay of every search stage."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa

from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import carve, joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import archive, game, package

from . import evidence, motor_archive
from . import tooth_rows as rows
from . import two_drives as study
from . import two_results as results

NAME = "two-drives"
FOLDER = Path("artifacts/experiments") / NAME
RECEIPT = Path("reports/two-drives-dataset.json")
PROOF = Path("reports/two-drives-audit.json")
CARD = Path("cards/two-drives.md")
SPLITS = {"train": study.SEARCH, "validation": ("validation",), "test": study.PANELS}
TEXT, INT, LONG, REAL, BOOL = pa.string(), pa.int16(), pa.int32(), pa.float64(), pa.bool_()
PAIR = pa.list_(pa.list_(LONG, 2))
ROTORS = pa.schema(
    dict(
        rotor=TEXT,
        teeth=INT,
        source=TEXT,
        origin=TEXT,
        atomic_numbers=pa.list_(pa.int8()),
        positions_angstrom=pa.list_(pa.list_(REAL, 3)),
        bond_index=PAIR,
    )
)
MASKS = pa.schema(
    dict(
        rotor=TEXT,
        mask=INT,
        rows=pa.list_(TEXT),
        canonical=INT,
        legacy_id=INT,
        rejected=TEXT,
        removed=pa.list_(LONG),
        caps=PAIR,
        cap_length_angstrom=REAL,
        atoms=LONG,
        carbons=LONG,
        hydrogens=LONG,
        bonds=LONG,
        inertia_amu_a2=REAL,
        radius_angstrom=REAL,
        center_change_angstrom=REAL,
    )
)
BUILD = pa.struct(dict(s8_mask=INT, h16_mask=INT, span=REAL, axial=REAL, clock=INT))
MEMBERS = pa.schema(dict(stage=TEXT, arm=TEXT, slot=INT, candidate=INT, source=TEXT, lane=INT))
PANELS = pa.schema(
    dict(
        id=TEXT,
        stage=TEXT,
        candidate=INT,
        build=BUILD,
        installation=archive.STRESS,
        labels=pa.list_(TEXT),
        speed_passed=INT,
        torque_passed=INT,
        passed=INT,
        score=REAL,
        work_tiebreak=REAL,
    )
)
PHYSICAL = (
    *rows.audit.RESULTS,
    "phase_std_teeth",
    "ideal_work_ev",
    "target_driver_rad_ps",
    "torque_pn_nm",
    "driver_inertia_ev_ps2",
    "follower_inertia_ev_ps2",
    "drag_ev_ps",
)
MEASUREMENTS = pa.schema(
    dict(
        id=TEXT,
        candidate=INT,
        drive=TEXT,
        case=TEXT,
        driver_start=INT,
        clock=INT,
        cold=BOOL,
        span_angstrom=REAL,
        axial_angstrom=REAL,
        scale=REAL,
        pitch_ps=REAL,
        load_pn_nm=REAL,
        pitches=INT,
        requested_steps=LONG,
        steps=LONG,
        dt_ps=REAL,
        **dict.fromkeys(PHYSICAL, REAL),
        status=TEXT,
        reason=TEXT,
        admissible=BOOL,
        credit=REAL,
        failures=pa.list_(TEXT),
    )
)
SCHEMAS = dict(members=MEMBERS, panels=PANELS, measurements=MEASUREMENTS)


def inputs():
    files = {
        "plan.json": study.CONFIG,
        "two-drive-verifier.json": study.VERIFIER,
        "rivals.json": game.CONFIG,
        "motor-league.json": study.motor_game.CONFIG,
        "robust.json": turn_live.RECIPES,
        "joint-design.json": joint.CONFIG,
        "selection.json": study.SEAL,
        "results.json": results.REPORT,
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }
    for source in study.SOURCES:
        files[source + ".json"] = Path("reports") / (source + ".json")
    return files


def sources():
    return {key: digest(path) for key, path in inputs().items()}


def scripts():
    return {
        m.__name__: digest(Path(m.__file__))
        for m in (rows, study, results, carve, archive, package, motor_archive)
    }


def drawings():
    """Store two base graphs and atom-level changes. Give aliases only a canonical pointer."""
    rotors = []
    masks = []
    for side in joint.KEYS:
        base = rows.material(side)[0]
        rotors.append(
            dict(
                rotor=side,
                teeth=base.teeth,
                source=turn_live.CAD[side],
                origin=base.origin,
                atomic_numbers=base.atoms.numbers.tolist(),
                positions_angstrom=base.atoms.xyz.tolist(),
                bond_index=base.bonds.tolist(),
            )
        )
        index = rows.inventory(side)
        ids = {mask: code for code, mask in index.legacy.items()}
        for m in range(1024):
            canonical = index.duplicates.get(m, None if m in index.rejected else m)
            record = dict(
                rotor=side,
                mask=m,
                rows=list(rows.recipe(m)),
                canonical=canonical,
                legacy_id=ids.get(canonical),
                rejected=index.rejected.get(m),
            )
            if canonical == m:
                item = rows.variant(side, m)
                part = item.part
                record.update(
                    removed=item.removed.tolist(),
                    caps=item.caps.tolist(),
                    cap_length_angstrom=carve.LENGTH,
                    atoms=len(part.atoms),
                    carbons=int((part.atoms.numbers == 6).sum()),
                    hydrogens=int((part.atoms.numbers == 1).sum()),
                    bonds=len(part.bonds),
                    inertia_amu_a2=part.inertia,
                    radius_angstrom=part.radius,
                    center_change_angstrom=item.checks["center_change_angstrom"],
                )
            masks.append(record)
    return dict(
        rotors=pa.Table.from_pylist(rotors, schema=ROTORS),
        masks=pa.Table.from_pylist(masks, schema=MASKS),
    )


def split_for(stage):
    for key, stages in SPLITS.items():
        if stage in stages:
            return key
    raise ValueError("Unknown launch stage")


def measurement(uid, j, name, slot, design, case, spec, v):
    is_torque = name == "torque"
    if is_torque:
        steps = v["requested_steps"]
        dt = case["pitch_ps"] * spec["pitches"] / steps
    else:
        steps, dt = rows.speed_grid(case, spec)
    if v["status"] != "unseated" and dt != v["dt_ps"]:
        raise ValueError("Different integration step in archive")
    return dict(
        id=uid,
        candidate=j,
        drive=name,
        case=archive.CASES[slot],
        driver_start=case["start"],
        clock=(design.clock - case["start"]) % 16,
        cold=case["cold"],
        span_angstrom=design.span + case["span_delta"],
        axial_angstrom=design.axial + case["axial_delta"],
        scale=case["scale"],
        pitch_ps=case["pitch_ps"],
        load_pn_nm=case["load_pn_nm"],
        pitches=spec["pitches"],
        requested_steps=steps,
        steps=v["steps"],
        dt_ps=dt,
        **{k: v.get(k) for k in PHYSICAL},
        status=v["status"],
        reason=v.get("reason"),
        admissible=v["admissible"],
        credit=v["credit"],
        failures=v["failures" if is_torque else "failed"],
    )


class Tables:
    def __init__(self):
        self.batches = defaultdict(list)
        self.pending = defaultdict(list)
        self.stage = None

    def flush(self, key):
        data = self.pending[key]
        if data:
            batch = pa.RecordBatch.from_pylist(data, schema=SCHEMAS[key[0]])
            if batch.to_pylist() != data:
                raise ValueError(f"Unexpected field or lossy table conversion in {key[0]}")
            self.batches[key].append(batch)
            data.clear()

    def add(self, name, item):
        key = (name, self.split)
        self.pending[key].append(item)
        if len(self.pending[key]) >= 2048:
            self.flush(key)

    def schedule(self, stage, groups):
        self.stage = stage
        self.split = split_for(stage)
        self.mode = study.mode(stage)
        self.labels = defaultdict(list)
        self.idx = {b: j for j, b in enumerate(study.unique(groups))}
        for arm, group in groups.items():
            for slot, e in enumerate(group):
                j = self.idx[e.design]
                if arm not in self.labels[j]:
                    self.labels[j].append(arm)
                self.add(
                    "members",
                    dict(
                        stage=stage, arm=arm, slot=slot, candidate=j, source=e.source, lane=e.lane
                    ),
                )

    def __call__(self, stage, i, j, design, stress, pair):
        if stage != self.stage or self.idx[design] != j:
            raise ValueError("Candidate does not belong to this stage")
        uid = f"{stage}.{i:04}"
        passed = [sum(z["admissible"] for z in pair[k]) for k in rows.DRIVES]
        score, work = rows.score(pair)
        self.add(
            "panels",
            dict(
                id=uid,
                stage=stage,
                candidate=j,
                installation=asdict(stress),
                build=dict(zip([f.name for f in BUILD], design.vector, strict=True)),
                labels=self.labels[j],
                passed=sum(passed),
                speed_passed=passed[0],
                torque_passed=passed[1],
                score=score,
                work_tiebreak=work,
            ),
        )
        for drive in rows.DRIVES:
            for slot, (case, row) in enumerate(zip(stress.trials(), pair[drive], strict=True)):
                self.add(
                    "measurements", measurement(uid, j, drive, slot, design, case, self.mode, row)
                )

    def table(self, name, split):
        key = name, split
        self.flush(key)
        return pa.Table.from_batches(self.batches[key])


def files(split):
    book = json.loads(study.SEAL.read_bytes())
    report = json.loads(results.REPORT.read_bytes())
    for k in SPLITS[split]:
        stamp = book["stages"][k] if k in study.STAGES else report["panels"][k]["stamp"]
        n = stamp["machines"]
        if (
            type(n) is not int
            or not 1 <= n <= 858
            or stamp["installations"] != len(study.installations()[k])
            or stamp["batches"] != stamp["installations"] * math.ceil(n / study.BLOCK)
        ):
            raise ValueError("Unexpected evidence size")
        for i in range(stamp["installations"]):
            for first in range(0, n, study.BLOCK):
                yield k, f"batch-{i:03}-{first:04}.json.gz"


def receipts(root, split):
    def items():
        for stage, key in files(split):
            path = root / stage / key
            if path.is_symlink() or not path.is_file() or path.stat().st_size > motor_archive.LIMIT:
                raise ValueError("Unexpected physical receipt")
            raw = path.read_bytes()
            yield dict(study=stage, file=key, raw=raw, sha256=motor_archive.check_bytes(key, raw))

    return pa.Table.from_pylist(list(items()), schema=evidence.SCHEMA)


def restore(root, split, table):
    if table.schema != evidence.SCHEMA:
        raise ValueError("Expected compressed physical receipts")
    allowed = {(stage, key): root / stage / key for stage, key in files(split)}
    for batch in table.to_batches(max_chunksize=8):
        for r in batch.to_pylist():
            k = (r["study"], r["file"])
            if k not in allowed or motor_archive.check_bytes(k[1], r["raw"]) != r["sha256"]:
                raise ValueError("Unexpected receipt or checksum")
            path = allowed.pop(k)
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as out:
                out.write(r["raw"])
    if allowed:
        raise ValueError("Missing paired launches")


def all_tables(root, sha):
    study.locked(sha)
    for name, table in drawings().items():
        yield name, "geometry", table
    data = Tables()
    compare_lock(json.loads(study.SEAL.read_bytes()), study.search(root, emit=data))
    for stage in study.PANELS:
        study.evaluate(root, stage, sha, emit=data)
    compare_lock(json.loads(results.REPORT.read_bytes()), results.measure(root, sha))
    for split in SPLITS:
        for name in SCHEMAS:
            yield name, split, data.table(name, split)
        yield "receipts", split, receipts(root, split)


def prepare(dest, root, sha):
    pkg = Package(dest, link_large=False)
    for name, path in inputs().items():
        pkg.add(path, "provenance/" + name)
    for name, split, table in all_tables(root, sha):
        package.store(pkg, name, split, split, table)
        print(name, split, len(table), flush=True)
    pkg.finish(CARD, "AtomPile Two Drives", "panels", {k: turn_live.CAD[k] for k in joint.KEYS})
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        selection=sha,
        protocol=study.PIN,
        package=digest(Path(__file__)),
        scripts=scripts(),
        sources=sources(),
        card=digest(CARD),
        counts=dict(pkg.totals),
    )


def audit(folder, sha, dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Use a new replay location")
    integrity.verify(folder, sha256=sha)
    if any(digest(folder / "provenance" / key) != value for key, value in sources().items()):
        raise ValueError("Different search, measurements or drawings")
    db = Snapshot(folder, sha256=sha)

    def table(name, split):
        return pa.Table.from_batches(list(db.batches(name, split)))

    for split in SPLITS:
        restore(dest, split, table("receipts", split))
    counts = defaultdict(dict)
    chosen = digest(study.SEAL)
    for key, split, expected in all_tables(dest, chosen):
        saved = table(key, split)
        if key == "masks":
            # Permit platform roundoff only for computed geometry statistics.
            if expected.schema != saved.schema or len(expected) != len(saved):
                raise ValueError("Different drawing inventory")
            for col in ("inertia_amu_a2", "radius_angstrom", "center_change_angstrom"):
                compare_lock(saved[col].to_pylist(), expected[col].to_pylist())
            drop = ["inertia_amu_a2", "radius_angstrom", "center_change_angstrom"]
            if not expected.drop(drop).equals(saved.drop(drop)):
                raise ValueError("Different rows, caps or atom IDs")
        elif key == "rotors":
            # The CAD alignment uses sums and trigonometry. Bond and atom IDs
            # remain exact even when different CPU libraries round differently.
            field = "positions_angstrom"
            if saved.schema != expected.schema or not saved.drop([field]).equals(
                expected.drop([field])
            ):
                raise ValueError("Different original gear graphs")
            compare_lock(saved[field].to_pylist(), expected[field].to_pylist())
        elif not package.equivalent(key, expected, saved):
            raise ValueError(f"Different records in {key}/{split}")
        counts[key][split] = len(expected)
        print("Verified", key, split, len(expected), flush=True)
    if dict(counts) != db.counts:
        raise ValueError("Unexpected number of physical rows")
    return dict(
        dataset=sha,
        protocol=study.PIN,
        selection=chosen,
        counts=dict(counts),
        package=digest(Path(__file__)),
        reports=sources(),
    )
