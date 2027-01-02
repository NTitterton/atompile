"""Compare a custom two-cut proposal against all fifteen alternatives."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from atompile import play_brakes as g


def obj(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return out


def load(file, limit):
    if str(file) == "-":
        data = sys.stdin.buffer.read(limit + 1)
    else:
        if file.is_symlink() or not file.is_file() or file.stat().st_size > limit:
            raise ValueError("Expected a small regular JSON file")
        data = file.read_bytes()
    if len(data) > limit:
        raise ValueError("Input too large")
    result = json.loads(data, object_pairs_hook=obj)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--prediction", type=Path, help="JSON from try_brakes.py or - for stdin")
    source.add_argument("--drawing", help="16 teeth with X and Y as the two blanks")
    source.add_argument("--check", type=Path, help="Recompute the scores in a saved record on CPU")
    ap.add_argument("--answer", help="Two cuts from 00 to 33")
    ap.add_argument("--opening", type=int, help="Optional inspector choice from 0 to 15")
    ap.add_argument("--fields", type=Path, help="Indexed fields, default runs/indexed-motion")
    ap.add_argument("--fine", action="store_true", help="Also run the two finer steps")
    ap.add_argument("--output", type=Path, help="Unused file for the masks and score table")
    ap.add_argument("--table", action="store_true", help="Include all 16 options and openings")
    a = ap.parse_args(argv)
    if (
        a.drawing is None
        and (a.answer is not None or a.opening is not None)
        or a.drawing is not None
        and a.answer is None
    ):
        ap.error("Use --drawing and --answer together, optionally with --opening")
    if a.check and (a.fields or a.fine or a.output):
        ap.error("--check reads an existing file")
    try:
        if a.check:
            doc = g.replay(load(a.check, g.LIMIT))
        else:
            prop = (
                g.from_player(load(a.prediction, 8192))
                if a.prediction
                else g.ballot(a.drawing, a.answer, a.opening)
            )
            if a.output and (
                a.output.is_symlink() or a.output.exists() or not a.output.parent.is_dir()
            ):
                ap.error("Use an unused output file in an existing directory")
            from nanollm.workshop import play_brakes as lab

            doc = g.replay(lab.simulate(prop, a.fields or Path("runs/indexed-motion"), a.fine))
            if a.output:
                raw = g.d.encode(doc)
                if len(raw) > g.LIMIT:
                    raise ValueError("Oversized launch record")
                with a.output.open("xb") as out:
                    out.write(raw)
                if g.d.encode(g.replay(load(a.output, g.LIMIT))) != raw:
                    raise ValueError("Different saved data")
        result = g.brief(doc)
        if a.table:
            result.update(choices=doc["choices"], comparisons=doc["summary"])
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        RecursionError,
    ) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
