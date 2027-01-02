"""Package or audit both teams of designers and inspectors against Cut Permutations."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import cache
from nanollm.workshop import permutation_package as pkg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--parent", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--folder", type=Path, default=pkg.STAGE)
    p.add_argument("--archive", type=Path, default=pkg.archive.FOLDER)
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--model-sha256")
    p.add_argument("--manifest")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    build = (args.parent, args.models, args.predictions, args.manifest)
    if args.action == "build":
        if not all(build) or args.verify or args.model_sha256:
            p.error("Use --parent, --models, --predictions and --manifest when building")
        if any(path.exists() or path.is_symlink() for path in (args.folder, pkg.EXPORT)):
            p.error("Use new package and receipt paths")
        args.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            dest = Path(tmp) / pkg.NAME
            cache.budget(Path(tmp), args.reserve_gb, 112_000_000)
            record = pkg.build(
                args.parent,
                args.models,
                args.predictions,
                dest,
                args.manifest,
                args.archive,
            )
            dest.rename(args.folder)
        atomic_json(pkg.EXPORT, record)
        print(record["model"])
    else:
        if not args.model_sha256 or any(build):
            p.error("Use --model-sha256 for an audit of the archive")
        import hf_probe

        with TemporaryDirectory() as temp:
            cache.budget(Path(temp), args.reserve_gb, 112_000_000)
            record = pkg.check(
                args.folder, args.model_sha256, args.archive, args.checkpoints, hf_probe.skeleton
            )
        record.update(script=digest(Path(__file__)), probe=digest(Path(hf_probe.__file__)))
        league.ensure(pkg.AUDIT, record, verify=args.verify)
        print(
            digest(pkg.AUDIT),
            len(record["operators"]),
            record["recovery"]["predictions"],
        )


if __name__ == "__main__":
    main()
