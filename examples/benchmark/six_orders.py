"""Ask all six orders, or pool a score file for the original AtomBench grader.

Use PYTHONPATH=src in the project root. Python standard library only.
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

from atompile import six_orders as m


def name(row):
    return f"{row['id']}.{row['order']}"


def export(rows):
    return b"".join(m.first.encode(dict(id=name(q), prompt=q["prompt"])) + b"\n" for q in rows)


def scores(line):
    if len(line) > 4096:
        raise ValueError("Score record too long")
    row = m.s.parse(line)
    if not isinstance(row, dict) or set(row) != {"id", "logits"} or not isinstance(row["id"], str):
        raise ValueError("Expected id and logits")
    v = row["logits"]
    if (
        not isinstance(v, list)
        or len(v) != 6
        or any(
            type(x) not in (int, float) or abs(x) > 3.4028234663852886e38 or not math.isfinite(x)
            for x in v
        )
    ):
        raise ValueError("Expected six finite scores in float32 range")
    return row["id"], list(struct.unpack("<6f", struct.pack("<6f", *v)))


def combine(rows, source):
    names = {name(q) for q in rows}
    by_id = {}
    for line in iter(lambda: source.readline(4097), b""):
        key, values = scores(line)
        if key not in names or key in by_id:
            raise ValueError("Unknown or repeated presentation")
        by_id[key] = values
    if set(by_id) != names:
        raise ValueError(f"Missing {len(names) - len(by_id)} presentations")
    return m.pooled([by_id[name(q)] for q in rows])


def submission(rows, votes):
    """Encode the winning option with the letter in the original prompt."""
    if len(votes) != m.N:
        raise ValueError("Expected all practice decisions")
    result = []
    for q, decision in zip(rows[: m.N], votes, strict=True):
        out = dict(id=q["id"], answer=m.s.LETTERS[decision["choice"]])
        if q["event"] == "forecast":
            out["probability"] = decision["probability"]
        result.append(m.first.encode(out))
    return b"\n".join(result) + b"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    present = actions.add_parser("export")
    present.add_argument("output", type=Path)
    group = actions.add_parser("pool")
    group.add_argument("scores", type=Path)
    group.add_argument("output", type=Path)
    replay = actions.add_parser("replay")
    replay.add_argument("player", choices=m.first.POLICIES)
    replay.add_argument("output", type=Path)
    replay.add_argument("--pin", required=True, help="SHA-256 of the registered score report")
    args = p.parse_args()
    rows = m.questions()
    if args.action == "export":
        payload = export(rows)
    elif args.action == "pool":
        with args.scores.open("rb") as f:
            payload = submission(rows, combine(rows, f))
    else:
        checked, tape = m.load(args.pin)
        votes = m.pooled(tape["scores"][args.player])
        payload = submission(checked, votes)
        if payload != m.submitted(args.player, votes, rows):
            raise ValueError("Replayed decisions changed")
    with args.output.open("xb") as f:
        f.write(payload)
    print(args.output, len(payload.splitlines()), m.first.sha(payload))


if __name__ == "__main__":
    main()
