"""Freeze a 4:1 choice before testing or resume the exact choice on a second host."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import tooth_results as indexing
import two_way_results as mounting

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint

STUDIES = {"bidirectional": mounting, "tooth-index": indexing}
PHASES = ("development", "shortlist", "validation", "selection")
REPORTS = Path("reports")


def read_batch(root, archive):
    """Use ordered development and validation inputs only, even with a complete archive."""
    if archive is None:
        return {p: mounting.base.read(root / (p + ".json")) for p in PHASES}
    with gzip.open(archive) as f:
        batch = json.load(f)
    if tuple(batch)[:4] != PHASES:
        raise ValueError("Expected both decisions in order")
    return {p: batch[p] for p in PHASES}


def identity(report, info, batch, table):
    """Hash all four original records including floating point probabilities."""
    if not info["roles"] or tuple(batch) != PHASES:
        raise ValueError("Incomplete choice")
    return dict(
        protocol=info["protocol"],
        static=info.get("static"),
        sources={k: fingerprint(v) for k, v in batch.items()},
        reference=info["reference"],
        stages=info["stages"],
        comparison=info["roles"],
        shortlist=batch["shortlist"]["choices"],
        choices=batch["selection"]["choices"],
        solver=digest(Path(report.study.__file__)),
        table_sha256=hashlib.sha256(table).hexdigest(),
    )


def process(name, root, archive, path, action, workers, snapshot, verify):
    report = STUDIES[name]
    study = report.study
    cfg = study.static.settings() if report is indexing else study.settings()
    batch = read_batch(root, archive)
    # This rebuilds both games and choices from the paired observations. The
    # public report verifier tolerates roundoff only in the game solver. Keep
    # the exact original records and fingerprints when continuing to new stages.
    info, table = report.summarize(cfg, batch, REPORTS)
    lock = identity(report, info, batch, table)
    if action == "freeze" and not path.exists():
        atomic_json(path, lock)
    if mounting.base.read(path) != lock:
        raise ValueError("Changed choice, ordering, earlier controls or solver")
    print(name, digest(path), lock["comparison"], flush=True)
    if action in ("test", "duration"):
        study.measured(cfg, action, root, batch["selection"], workers, verify, snapshot)
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=STUDIES)
    p.add_argument("action", choices=("freeze", "check", "test", "duration"))
    p.add_argument("--root", type=Path, help="Working folder, defaults to runs/STUDY")
    p.add_argument(
        "--from-archive", type=Path, help="Read development and validation from a reviewed archive"
    )
    p.add_argument("--lock", type=Path, help="Choice record, defaults to reports/STUDY-choice.json")
    p.add_argument(
        "--snapshot",
        type=Path,
        default=indexing.study.fb.SNAPSHOT,
        help="Full v1 or --rotors tables",
    )
    p.add_argument("--workers", type=int, choices=range(1, 11), default=2)
    p.add_argument("--verify", action="store_true", help="Check a completed test or duration stage")
    a = p.parse_args()
    if a.verify and a.action not in ("test", "duration"):
        p.error("Use check to verify a frozen choice")
    root = a.root or STUDIES[a.name].study.RUNS
    path = a.lock or REPORTS / f"{a.name}-choice.json"
    if root.resolve().is_relative_to(a.snapshot.resolve()) or path.resolve().is_relative_to(
        a.snapshot.resolve()
    ):
        p.error("Keep results outside the snapshot")
    process(a.name, root, a.from_archive, path, a.action, a.workers, a.snapshot, a.verify)


if __name__ == "__main__":
    main()
