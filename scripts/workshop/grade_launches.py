"""Check the two launch panels and grade already committed one-tooth submissions."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from atompile import launch_results as g
from atompile.fetch import digest
from nanollm.workshop import launch_players as p

io = p.io
OUT = Path("reports/launch-repair.json")
RAW = Path("reports/launch-repair.json.gz")
LIMIT = 3_000_000


def grade(picks, answers, verify, reserve):
    if any(k.is_symlink() or k.exists() != verify for k in (OUT, RAW)):
        raise ValueError("Write the grade once, then verify")
    note, (panel, _, starting), logp = p.locked(picks)
    if digest(io.OUT["answers"]) != answers:
        raise ValueError("Need verified alternative measurements")
    again, _, options = io.archive("answers", note["plan"], picks, "check")
    if panel != again:
        raise ValueError("Different starting panels")
    body, rows = g.evaluate(panel, starting, options, note, logp)
    payload = io.encode(rows)
    if len(payload) > LIMIT:
        raise ValueError("Oversized detail table")
    if not verify:
        p.cache.budget(OUT.parent, reserve, 2 * LIMIT)
        io.search.src.write_once(RAW, gzip.compress(payload, mtime=0), False)
    if io.encode(io.search.raw(RAW, LIMIT)) != payload:
        raise ValueError("Changed individual outcomes")
    header = dict(
        version="launch-grades-1",
        rules=io.PIN,
        plan=note["plan"],
        grades=digest(Path(g.__file__)),
        runner=digest(Path(__file__)),
        inputs=note["inputs"],
        choices=picks,
        answers=answers,
        details=digest(RAW),
    )
    result = dict(**header, **body)
    io.search.src.write_once(OUT, io.encode(result), verify)
    print(OUT, digest(OUT), body["primary"], flush=True)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("record", "verify"))
    cli.add_argument("--picks", required=True)
    cli.add_argument("--answers", required=True)
    cli.add_argument("--reserve-gb", type=float, default=10)
    args = cli.parse_args()
    grade(args.picks, args.answers, args.mode == "verify", args.reserve_gb)


if __name__ == "__main__":
    main()
