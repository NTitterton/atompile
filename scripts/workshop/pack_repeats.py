"""Build or verify the Mounting Repeats training supplement."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import cache, shims
from nanollm.workshop import mounting_repeats as study
from nanollm.workshop import repeat_archive as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--sha256", help="Trusted manifest SHA-256 for audit")
    p.add_argument("--source", type=Path, default=shims.ROOT)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.action == "build":
        if (
            args.sha256
            or args.verify
            or any(k.exists() or k.is_symlink() for k in (args.folder, data.RECEIPT))
        ):
            p.error("Use new destination and receipt paths")
        args.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            cache.budget(Path(tmp), args.reserve_gb, 90_000_000)
            folder = Path(tmp) / data.NAME
            record = data.prepare(folder, args.source, args.root)
            folder.rename(args.folder)
        atomic_json(data.RECEIPT, record)
        print(record["sha256"])
    else:
        if not args.sha256:
            p.error("Supply the trusted --sha256 for verification")
        with TemporaryDirectory() as tmp:
            cache.budget(Path(tmp), args.reserve_gb, 40_000_000)
            proof = data.check(args.folder, args.sha256, Path(tmp) / "replay")
        league.ensure(data.PROOF, proof, verify=args.verify)
        print(proof["counts"])


if __name__ == "__main__":
    main()
