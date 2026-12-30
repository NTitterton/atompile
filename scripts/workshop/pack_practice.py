"""Export the public machine practice records or check their physical grades."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json, gigabytes
from nanollm.workshop import practice_archive as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256", help="Trusted digest of the published manifest")
    p.add_argument(
        "--tables", action="store_true", help="Check the Parquet files alone against the checkout"
    )
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.action == "build":
        if (
            args.verify
            or args.tables
            or args.sha256
            or any(k.exists() or k.is_symlink() for k in (args.folder, data.RECEIPT))
        ):
            p.error("Use a new destination and receipt")
        args.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.folder.parent) as temp:
            if shutil.disk_usage(temp).free < gigabytes(args.reserve_gb) + 64_000_000:
                p.error("Keep the requested reserve plus 64 MB free")
            dest = Path(temp) / data.NAME
            result = data.prepare(dest)
            dest.rename(args.folder)
        atomic_json(data.RECEIPT, result)
        print(result["sha256"])
    else:
        if not args.sha256 or args.tables and not args.verify:
            p.error("Supply --sha256. Use --verify with --tables")
        if data.PROOF.is_symlink() or data.PROOF.exists() != args.verify:
            p.error("Choose a fresh audit path or --verify the saved one")
        proof = data.check(args.folder, args.sha256, args.tables)
        if args.verify:
            if data.s.parse(data.PROOF.read_bytes()) != proof:
                raise ValueError("Changed practice audit")
        else:
            atomic_json(data.PROOF, proof)
        print(proof["decisions"], proof["summary_sha256"])


if __name__ == "__main__":
    main()
