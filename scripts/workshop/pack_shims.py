"""Release or independently rebuild AtomPile Shims from compressed measurements."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import cache, shims
from nanollm.workshop import shim_archive as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["build", "audit"])
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--root", type=Path, default=shims.ROOT)
    p.add_argument("--choices", help="Published deployment SHA-256 for build")
    p.add_argument("--sha256", help="Dataset manifest SHA-256 for audit")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    args = p.parse_args()
    if args.action == "build":
        if not args.choices or args.sha256 or args.verify:
            p.error("Supply only --choices to build")
        if any(p.exists() or p.is_symlink() for p in (args.folder, data.RECEIPT)):
            p.error("Use a fresh dataset folder and receipt")
        args.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            cache.budget(Path(tmp), args.reserve_gb, 160_000_000)
            folder = Path(tmp) / data.NAME
            proof = data.prepare(folder, args.root, args.choices)
            folder.rename(args.folder)
        atomic_json(data.RECEIPT, proof)
        print(proof["sha256"])
    else:
        if not args.sha256 or args.choices:
            p.error("Supply only --sha256 to check a dataset")
        with TemporaryDirectory() as tmp:
            cache.budget(Path(tmp), args.reserve_gb, 60_000_000)
            proof = data.check(args.folder, args.sha256, Path(tmp) / "replay")
        league.ensure(data.PROOF, proof, verify=args.verify)
        print(proof["counts"])


if __name__ == "__main__":
    main()
