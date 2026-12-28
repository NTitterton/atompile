"""AtomPile tables for adjustable mounts and their two-player payoff matrices."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears import joint, turn_live
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint
from nanollm.rival import archive, game, package

from . import evidence, motor_archive, shims
from . import shim_audit as audit
from . import shim_fit as fit
from . import shim_match as match
from . import shim_prefix as prefix
from . import shim_resolution as resolution
from . import tooth_rows as rows
from . import two_archive as two

NAME = "shims"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/shims.md")
RECEIPT = Path("reports/shims-dataset.json")
PROOF = Path("reports/shims-audit.json")
SPLITS = {"train": ("train",), "test": shims.PANELS[1:]}
TXT, INT, REAL = pa.string(), pa.int16(), pa.float64()
GAMES = pa.schema(
    dict(
        id=TXT,
        stage=TXT,
        installation=archive.STRESS,
        prompt=TXT,
        machines=pa.list_(two.BUILD, 6),
        candidate=pa.list_(INT, 6),
        passed=pa.list_(pa.list_(pa.int8(), 8), 6),
        score=pa.list_(REAL, 6),
        work=pa.list_(REAL, 6),
    )
)
DECISIONS = pa.schema(
    dict(
        id=TXT,
        role=TXT,
        policy=TXT,
        seed=pa.int32(),
        action=INT,
        symbol=TXT,
        candidate=INT,
        score=REAL,
        logits=pa.list_(REAL),
        alternate=INT,
    )
)
ROTORS = pa.schema([*two.ROTORS, pa.field("mask", INT)])


def inputs():
    return {
        "plan.json": shims.CONFIG,
        "two-drives.json": shims.study.CONFIG,
        "two-drive-verifier.json": shims.study.VERIFIER,
        "selection.json": shims.study.SEAL,
        "training.json": shims.TRAIN,
        "resolution-plan.json": resolution.CONFIG,
        "resolution.json": resolution.REPORT,
        "choices.json": shims.SEAL,
        "results.json": shims.REPORT,
        "rivals.json": game.CONFIG,
        "robust.json": turn_live.RECIPES,
        "joint-design.json": joint.CONFIG,
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def sources():
    return {k: digest(v) for k, v in inputs().items()}


def scripts():
    return {
        m.__name__: digest(Path(m.__file__))
        for m in (
            shims,
            fit,
            audit,
            match,
            prefix,
            shims.study,
            rows,
            two,
            motor_archive,
            package,
            resolution,
            resolution.shim_game,
        )
    }


def rotors():
    """Publish the actual cut atoms with consecutive IDs after adding caps."""
    out = []
    for side, m in zip(joint.KEYS, shims.originals()[0].masks, strict=True):
        part = rows.variant(side, m).part
        out.append(
            dict(
                rotor=side,
                teeth=part.teeth,
                source=turn_live.CAD[side],
                origin=part.origin,
                mask=m,
                atomic_numbers=part.atoms.numbers.tolist(),
                positions_angstrom=part.atoms.xyz.tolist(),
                bond_index=part.bonds.tolist(),
            )
        )
    return pa.Table.from_pylist(out, schema=ROTORS)


def game_row(panel, i, site, labels):
    menu = shims.choices(site)
    indexes = {b: j for j, b in enumerate(dict.fromkeys(menu))}
    bits = fit.verdicts([labels])
    if len(labels) != len(menu) or any(
        labels[j] != labels[menu.index(b)] for j, b in enumerate(menu)
    ):
        raise ValueError("Equivalent machines need identical results")
    return dict(
        id=f"{panel}.{i:04d}",
        stage=panel,
        installation=asdict(site),
        prompt=prefix.prompt(site),
        machines=[dict(zip(two.BUILD.names, b.vector, strict=True)) for b in menu],
        candidate=[indexes[b] for b in menu],
        passed=bits[0].tolist(),
        score=match.score_matrix(bits)[0].tolist(),
        work=[r["work"] for r in labels],
    )


def decisions(row, i, doc):
    """Materialize held-out answers. Tester entries get no private designer answer."""
    calc = doc["scores"]
    chosen = calc["choices"]
    original = calc["logits"]["base"][i]
    for key in (
        "base",
        *[fit.name(seed, k) for seed in shims.settings()["fit"]["seeds"] for k in fit.POLICIES],
        *sorted(doc["controls"]),
    ):
        seed, _, role = key.partition("-")
        challenger = role == "tester"
        control = key in doc["controls"]
        index = doc["controls"][key][i] if control else chosen[key][i]
        scores = None
        if not control:
            if challenger:
                scores = audit.tester(np.asarray([calc["logits"][key][i]]), np.asarray([original]))[
                    0
                ].tolist()
            else:
                scores = calc["logits"][key][i][:6]
            if scores.index(max(scores)) != index:
                raise ValueError("Unmatched recorded decision")
        yield dict(
            id=row["id"],
            role="tester" if challenger else "designer",
            policy=role or key,
            seed=int(seed) if role else None,
            action=index,
            symbol=(shims.STARTS if challenger else shims.CODES)[index],
            candidate=None if challenger else row["candidate"][index],
            score=None if challenger else row["score"][index],
            logits=scores,
            alternate=None if control else doc["alternate"]["choices"][key][i],
        )


class Measurements:
    def __init__(self):
        self.batches = []
        self.pending = []

    def flush(self):
        if self.pending:
            self.batches.extend(
                pa.Table.from_pylist(self.pending, schema=two.MEASUREMENTS).to_batches()
            )
            self.pending = []

    def __call__(self, panel, i, site, records):
        spec = shims.mode("test" if panel == resolution.PANEL else panel)
        builds = list(dict.fromkeys(shims.choices(site)))
        for j, (b, pair) in enumerate(zip(builds, records, strict=True)):
            for drive in rows.DRIVES:
                for slot, (case, r) in enumerate(zip(site.trials(), pair[drive], strict=True)):
                    self.pending.append(
                        two.measurement(f"{panel}.{i:04d}", j, drive, slot, b, case, spec, r)
                    )
        if len(self.pending) >= 2048:
            self.flush()

    def table(self):
        self.flush()
        return pa.Table.from_batches(self.batches)


def evidence_paths(split):
    if split == resolution.PANEL:
        for i in resolution.indices():
            yield split, f"site-{i:04d}.json.gz"
        return
    for panel in SPLITS[split]:
        for i in range(shims.settings()["panels"][panel]["count"]):
            yield panel, f"site-{i:04d}.json.gz"


def receipts(root, split):
    def emit():
        for panel, key in evidence_paths(split):
            path = root / panel / key
            if not path.is_file() or path.is_symlink() or path.stat().st_size > motor_archive.LIMIT:
                raise ValueError("Unexpected Shims receipt")
            raw = path.read_bytes()
            yield dict(study=panel, file=key, sha256=motor_archive.check_bytes(key, raw), raw=raw)

    return pa.Table.from_pylist(list(emit()), schema=evidence.SCHEMA)


def restore(dest, split, table):
    if table.schema != evidence.SCHEMA:
        raise ValueError("Expected compressed Shims receipts")
    paths = {(panel, key): dest / panel / key for panel, key in evidence_paths(split)}
    for chunk in table.to_batches(max_chunksize=16):
        for r in chunk.to_pylist():
            k = r["study"], r["file"]
            if k not in paths or motor_archive.check_bytes(k[1], r["raw"]) != r["sha256"]:
                raise ValueError("Unrecognized or damaged receipt")
            path = paths.pop(k)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(r["raw"])
    if paths:
        raise ValueError("Incomplete set of Shims receipts")


def all_tables(root, sha):
    shims.locked(sha)
    choices = fit.read(shims.SEAL)
    yield "rotors", "geometry", rotors()
    recovered = {}
    for split, panels in SPLITS.items():
        m = Measurements()
        games = []
        picks = []
        for k in panels:
            stamp, labels = shims.run(root, k, sha256=None if k == "train" else sha, emit=m)
            if k == "train":
                compare_lock(fit.read(shims.TRAIN), stamp)
                if (
                    audit.controls(labels, shims.sites()["train"], shims.sites()["test"])
                    != choices["controls"]
                ):
                    raise ValueError("Unreproducible baselines")
            else:
                recovered[k] = (stamp, labels)
            for i, (site, results) in enumerate(zip(shims.sites()[k], labels, strict=True)):
                row = game_row(k, i, site, results)
                games.append(row)
                if k != "train":
                    picks.extend(decisions(row, i, choices))
        yield "games", split, pa.Table.from_pylist(games, schema=GAMES)
        if picks:
            yield "decisions", split, pa.Table.from_pylist(picks, schema=DECISIONS)
        yield "measurements", split, m.table()
        yield "receipts", split, receipts(root, split)
    compare_lock(fit.read(shims.REPORT), match.report(root, sha, data=recovered))
    # Keep the exploratory fidelity check physically separate from all learning and deployment.
    yield from resolution_tables(root)


def resolution_tables(root):
    m = Measurements()
    note, labels = resolution.run(root, emit=m)
    compare_lock(fit.read(resolution.REPORT), note)
    games = [
        game_row(resolution.PANEL, i, shims.sites()["train"][i], r)
        for i, r in zip(resolution.indices(), labels, strict=True)
    ]
    yield "games", resolution.PANEL, pa.Table.from_pylist(games, schema=GAMES)
    yield "measurements", resolution.PANEL, m.table()
    yield "receipts", resolution.PANEL, receipts(root, resolution.PANEL)


def recover_labels(db, split):
    """Exact matrices, prompts and work values from the public games table alone."""
    data = {k: [] for k in SPLITS[split]}
    for b in db.batches("games", split):
        if b.schema != GAMES:
            raise ValueError("Unexpected game table")
        for row in b.to_pylist():
            k = row["stage"]
            if k not in data or len(data[k]) >= len(shims.sites()[k]):
                raise ValueError("Unexpected stage or group count")
            i = len(data[k])
            labels = [
                dict(passed=g, work=w) for g, w in zip(row["passed"], row["work"], strict=True)
            ]
            if game_row(k, i, shims.sites()[k][i], labels) != row:
                raise ValueError("Different prompt, conditions, score or machine")
            data[k].append(labels)
    for k, labels in data.items():
        record = (
            fit.read(shims.TRAIN) if k == "train" else fit.read(shims.REPORT)["panels"][k]["stamp"]
        )
        if fingerprint(labels) != record["labels"]:
            raise ValueError("Changed training or held-out rewards")
    return data


def prepare(dest, root, sha):
    pkg = Package(dest, link_large=False)
    for key, path in inputs().items():
        pkg.add(path, "provenance/" + key)
    for key, split, table in all_tables(root, sha):
        package.store(pkg, key, split, split, table)
        print(key, split, len(table), flush=True)
    pkg.finish(CARD, "AtomPile Shims", "games", {k: turn_live.CAD[k] for k in joint.KEYS})
    return dict(
        **integrity.verify(dest, sha256=digest(dest / "manifest.json")),
        choices=sha,
        protocol=shims.PIN,
        package=digest(Path(__file__)),
        scripts=scripts(),
        sources=sources(),
        card=digest(CARD),
        counts=dict(pkg.totals),
    )


def check(folder, sha, dest):
    if dest.exists() or dest.is_symlink():
        raise ValueError("Replay needs a fresh directory")
    integrity.verify(folder, sha256=sha)
    if any(digest(folder / "provenance" / k) != v for k, v in sources().items()):
        raise ValueError("Different archive sources")
    db = Snapshot(folder, sha256=sha)

    def table(name, split):
        return pa.Table.from_batches(list(db.batches(name, split)))

    for split in SPLITS:
        restore(dest, split, table("receipts", split))
        recover_labels(db, split)
    restore(dest, resolution.PANEL, table("receipts", resolution.PANEL))
    counts = {}
    answers = digest(shims.SEAL)
    for key, split, expected in all_tables(dest, answers):
        saved = table(key, split)
        if key == "rotors":
            column = "positions_angstrom"
            if saved.schema != expected.schema or not saved.drop([column]).equals(
                expected.drop([column])
            ):
                raise ValueError("Different atom types or bonds")
            compare_lock(saved[column].to_pylist(), expected[column].to_pylist())
        elif not package.equivalent(key, expected, saved):
            raise ValueError("Unmatched " + key + " " + split)
        counts.setdefault(key, {})[split] = len(expected)
        print("Checked", key, split, len(expected), flush=True)
    if counts != db.counts:
        raise ValueError("Different table count")
    return dict(
        dataset=sha,
        choices=answers,
        protocol=shims.PIN,
        package=digest(Path(__file__)),
        sources=sources(),
        counts=counts,
    )
