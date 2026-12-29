"""Generate both orders of the same practice decisions before looking at scores."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.workshop import practice_briefs as b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--check", action="store_true", help="Check only the recorded inputs")
    p.add_argument("--seal", help="Trusted question receipt SHA-256")
    p.add_argument("--shims", type=Path, default=b.SHIMS)
    p.add_argument("--rebuild", type=Path)
    p.add_argument(
        "--manifest", help="Rebuild dataset manifest digest, to replace the private draft folder"
    )
    args = p.parse_args()
    if args.record == bool(args.seal):
        p.error("Set --seal only when checking the originals")
    if bool(args.rebuild) != bool(args.manifest):
        p.error("Supply both Rebuild arguments together")
    if args.record:
        if any(q.exists() or q.is_symlink() for q in (b.QUESTIONS, b.SHIFTED, b.RAW, b.REPORT)):
            p.error("Use fresh paths")
        items = b.build(args.shims, args.rebuild or b.rebuild.r.ROOT, args.manifest)
        info = b.receipt(items)
        b.HOME.mkdir(exist_ok=True, parents=True)
        for path, content in (
            (b.QUESTIONS, b.printed(items)),
            (b.SHIFTED, b.printed(items, True)),
            (b.RAW, gzip.compress(b.encode(items), mtime=0)),
        ):
            with path.open("xb") as out:
                out.write(content)
        atomic_json(b.REPORT, info)
    earlier = b.recover(args.seal or digest(b.REPORT))
    if args.verify and b.encode(earlier) != b.encode(
        b.build(args.shims, args.rebuild or b.rebuild.r.ROOT, args.manifest)
    ):
        raise ValueError("Could not recreate identical inputs")
    print(b.check(earlier), digest(b.REPORT))


if __name__ == "__main__":
    main()
