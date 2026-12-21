"""Reconstruct both cold-start games, all signed trials, decisions and comparisons."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import cold_package as package
import numpy as np
import pyarrow as pa

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint
from nanollm.transmission import cold

freeze = package.freeze
R = package.R


def restore(db, source):
    """Use the raw record in each launch to rederive all typed fields in both tables."""
    names = tuple(freeze.STUDIES)
    if tuple(source) != names:
        raise ValueError("Different study order")
    books = {}
    for k, book in source.items():
        if tuple(book) != package.pairs.study.STAGES:
            raise ValueError("Missing stages")
        books[k] = {s: dict(v, rows=[]) if s in package.PLAN else v for s, v in book.items()}
    verified = {}
    for stage, splits in package.PLAN.items():
        for part in splits.values():
            for name in ("pairs", "starts"):
                t = pa.Table.from_batches(list(db.batches(name, part)))
                verified[name, part] = t
            for r in t.select(["study", "order", "record_json"]).to_pylist():
                dest = books[r["study"]][stage]["rows"]
                if r["order"] != len(dest):
                    raise ValueError("Wrong signed order")
                dest.append(json.loads(r["record_json"]))
    expected = package.tables(books)
    if {(r["config"], r["split"]) for r in db.tables()} != expected.keys() or any(
        not t.equals(verified[k]) for k, t in expected.items()
    ):
        raise ValueError("Wrong cold-start measurements or game keys")
    return books


def replay(name, records, ref, choice):
    report = freeze.STUDIES[name]
    cfg = report.study.static.settings() if report is freeze.indexing else report.study.settings()
    prefix = {k: records[k] for k in freeze.PHASES}
    data, table = report.summarize(cfg, prefix, R)
    lock = freeze.identity(report, data, prefix, table)
    if lock != choice:
        raise ValueError("Changed selections before testing")
    info, table = report.summarize(cfg, records, R)
    with gzip.open(R / report.ARCHIVE) as f:
        if json.load(f) != records:
            raise ValueError("Different archived records")
    info.update(archive=digest(R / report.ARCHIVE), readings=hashlib.sha256(table).hexdigest())
    if ref != info:
        raise ValueError("Different paired measurements")
    return dict(
        trials=info["trials"],
        steps=info["steps"],
        selection=fingerprint(lock),
        roles=info["roles"],
        readings=info["readings"],
    )


def solve(folder, sha, stored):
    results = {}
    for arm in cold.ARMS:
        model = cold.ColdGame.open(folder, sha256=sha, arm=arm)
        a, b = model.self_play()
        detail = (
            stored["tooth-index"]["shortlist"]["detail"]
            if arm == "index"
            else stored["bidirectional"]["shortlist"]["detail"][arm]
        )
        if not all(
            np.allclose(x, detail[k], rtol=0, atol=1e-10)
            for x, k in ((a, "designer"), (b, "challenger"))
        ):
            raise ValueError("Changed average strategies")
        bounds = model.bounds(a, b)
        if not bounds["lower"] - 1e-7 <= detail["exact"] <= bounds["upper"] + 1e-7:
            raise ValueError("Game value outside computed bounds")
        results[arm] = dict(
            designs=len(a), triples=len(b), steps=model.rounds, value=detail["exact"]
        )
    return results


def check(folder, sha):
    report = verify(folder, sha256=sha)
    db = Snapshot(folder, sha256=sha)
    files = folder / "provenance"
    for k, v in package.FILES.items():
        if digest(files / k) != digest(v):
            raise ValueError("Changed protocol or report")
    books = restore(db, json.loads((files / "sources.json").read_bytes()))
    studies = {
        name: replay(
            name,
            book,
            json.loads((files / (name + "-outcomes.json")).read_bytes()),
            json.loads((files / (name + "-choice.json")).read_bytes()),
        )
        for name, book in books.items()
    }
    cases = {}
    training = set()
    for split in db.counts["pairs"]:
        p = pa.Table.from_batches(list(db.batches("pairs", split)))
        cases[split] = set(p["installation"].to_pylist())
        if split == "train":
            training = set(p["pair_id"].to_pylist())
    repetitions = set.intersection(cases["train"], cases["validation"])
    extra = cases["repeat"] | cases["duration"] | cases["duration_repeat"]
    if (
        len(training) != 1737
        or len(repetitions) != 1
        or cases["train"] & cases["test"]
        or cases["validation"] & cases["test"]
        or extra != cases["test"]
        or cases["repeat"] != cases["test"]
        or cases["duration"] != cases["duration_repeat"]
    ):
        raise ValueError("Unexpected installation reuse")
    return dict(
        **report,
        studies=studies,
        games=solve(folder, sha, books),
        unique_training_pairs=len(training),
        shared_nominal=sorted(repetitions),
        installations={k: len(v) for k, v in cases.items()},
        reader=digest(Path(__file__)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = check(args.folder, args.sha256)
    if args.out:
        atomic_json(args.out, result)
    print(result)
