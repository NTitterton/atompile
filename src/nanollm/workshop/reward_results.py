"""Replay the two fine grids on the eight answers frozen before any test measurements."""

from __future__ import annotations

import gzip
from pathlib import Path

from atompile import reward_results as score
from atompile.fetch import digest

from . import reward_steps as practice

d, r, read = score.d, score.r, score.ballot
runner = practice.runner
PHASES = practice.PHASES
CLI = Path("scripts/workshop/reward_results.py")


def source(pin):
    return dict(
        choices=pin,
        protocol=r.PIN,
        source=runner.header(pin),
        label=digest(Path(r.__file__)),
        simulation=digest(Path(practice.__file__)),
        tally=digest(Path(score.__file__)),
        ballot=digest(Path(read.__file__)),
        schedule=digest(Path(practice.fine.__file__)),
        runner=digest(Path(__file__)),
        cli=digest(CLI),
    )


def launch(phase, pin, root, fields, workers, reserve, limit=0):
    choices = read.locked(pin)
    names = choices["measurement"]["words"]
    practice.measure(phase, names, source(pin), root, fields, workers, reserve, limit=limit)


def collect(phase, pin, root, reserve, expected=None):
    new = phase == "record"
    if (
        phase not in ("record", "verify", "check")
        or (phase == "check") != (expected is not None)
        or any(f.is_symlink() or f.exists() == new for f in (score.REPORT, score.TAPE))
    ):
        raise ValueError("Record once before verifying the posted comparison")
    choices = read.locked(pin)
    stamp = source(pin)
    words = choices["measurement"]["words"]
    if phase == "check":
        previous = d.read(score.REPORT, expected)
        rows = d.read(score.TAPE, previous["archive"], r.MAX, packed=True)
    else:
        rows = practice.fine.collect(root, words, stamp)
    runner.control(d.REFERENCE, rows[d.REFERENCE])
    summary = score.rebuild(pin, choices, rows)
    data = d.encode(rows)
    if len(data) > r.MAX:
        raise ValueError("Unexpected raw archive size")
    if new:
        practice.search.m.f.budget(score.REPORT.parent, reserve, 2 * r.MAX)
        practice.search.src.write_once(
            score.TAPE, gzip.compress(data, compresslevel=6, mtime=0), False
        )
    sha = digest(score.TAPE)
    if d.read(score.TAPE, sha, r.MAX, packed=True) != rows:
        raise ValueError("Different archived launch data")
    report = dict(**summary, archive=sha, repeated=len(words) * 1280, job=stamp)
    if report["launches"] != report["repeated"]:
        raise ValueError("Invalid traversal size")
    practice.search.src.write_once(score.REPORT, d.encode(report), not new)
    receipt = digest(score.REPORT)
    if (expected is not None and receipt != expected) or score.checked(receipt) != report:
        raise ValueError("Different replay or publication")
    print(
        score.REPORT,
        receipt,
        report["launches"],
        report["against"][score.CONTROL]["mean"],
        report["sensitivity"]["bands"][score.CONTROL]["interval"],
        report["improved"],
        flush=True,
    )
