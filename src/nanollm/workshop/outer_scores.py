"""Complete the union of both blind choices, sharing exact oriented measurements."""

from __future__ import annotations

import gzip
from pathlib import Path

from atompile import outer_scores as score
from atompile.fetch import digest

from . import reward_steps as practice

d, r, read = score.d, score.r, score.ballot
runner = practice.runner
PHASES = practice.PHASES
CLI = Path("scripts/workshop/outer_scores.py")


def source(pin):
    return dict(
        plan=pin,
        protocol=score.o.PIN,
        original=digest(Path(score.earlier.__file__)),
        source=runner.header(pin),
        label=digest(Path(r.__file__)),
        simulation=digest(Path(practice.__file__)),
        tally=digest(Path(score.__file__)),
        ballot=digest(Path(read.__file__)),
        schedule=digest(Path(practice.fine.__file__)),
        runner=digest(Path(__file__)),
        cli=digest(CLI),
    )


def prepare(choices, rewards, verify, reserve):
    path = score.PLAN
    if path.is_symlink() or path.exists() != verify:
        raise ValueError("Make or check the registered schedule")
    doc = score.schedule(choices, rewards)
    prep = d.encode(doc)
    if len(prep) > d.LIMIT:
        raise ValueError("Oversized schedule")
    practice.search.m.f.budget(path.parent, reserve, len(prep) * 2)
    practice.search.src.write_once(path, prep, verify)
    print(path, digest(path), len(doc["reuse"]), len(doc["measure"]), doc["additional"], flush=True)


def launch(phase, pin, root, fields, workers, reserve, limit=0):
    choices = score.locked(pin)
    names = choices["measure"]
    practice.measure(phase, names, source(pin), root, fields, workers, reserve, limit=limit)


def collect(phase, pin, reference, root, reserve, expected=None):
    new = phase == "record"
    if (
        phase not in ("record", "verify", "check")
        or (phase == "check") != (expected is not None)
        or any(f.is_symlink() or f.exists() == new for f in (score.REPORT, score.TAPE))
    ):
        raise ValueError("Record once before verifying the posted comparison")
    choices = score.locked(pin)
    stamp = source(pin)
    words = choices["measure"]
    if phase == "check":
        previous = d.read(score.REPORT, expected)
        rows = d.read(score.TAPE, previous["archive"], r.MAX, packed=True)
    else:
        rows = practice.fine.collect(root, words, stamp)
    runner.control(d.REFERENCE, rows[d.REFERENCE])
    summary = score.rebuild(pin, choices, reference, rows)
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
    if report["additional"] != report["repeated"]:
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
