"""Derive or verify every public practice answer using the source studies."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from nanollm.workshop import practice_results as g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/experiments"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument(
        "--check", action="store_true", help="Check public controls and receipts only"
    )
    args = p.parse_args()
    if args.record and any(q.exists() or q.is_symlink() for q in (g.KEY, g.PROOF)):
        p.error("Use a fresh destination")
    if args.check:
        g.b.recover(g.practice.RECEIPT)
        data = g.practice.parse(g.KEY.read_bytes())
    else:
        data = g.build(args.root / "shims", args.root / "rebuild", args.root / "sectors")
    evidence = g.receipt(data)
    raw = g.b.encode(data) + b"\n"
    if args.record:
        with g.KEY.open("xb") as stream:
            stream.write(raw)
        atomic_json(g.PROOF, evidence)
    if g.KEY.read_bytes() != raw or g.b.read(g.PROOF) != evidence:
        raise ValueError("Changed decisions or answers")
    print(evidence["key_sha256"], len(data["items"]))


if __name__ == "__main__":
    main()
