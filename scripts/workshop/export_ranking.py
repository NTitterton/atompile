"""Export every Edit Ranking adapter or check recovery against public game tables."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import cache, ranking_archive
from nanollm.workshop import ranking_package as package


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--root", type=Path, default=package.k.ROOT)
    p.add_argument("--folder", type=Path, default=package.STAGE)
    p.add_argument("--model-sha256")
    p.add_argument("--original", type=Path, default=package.p.original.FOLDER)
    p.add_argument("--seal")
    p.add_argument("--manifest")
    p.add_argument("--archive", type=Path, default=ranking_archive.FOLDER)
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        if not (a.seal and a.manifest) or a.verify or a.model_sha256:
            p.error("Use --seal and --manifest when building")
        if any(path.exists() or path.is_symlink() for path in (a.folder, package.EXPORT)):
            p.error("Use a new package and receipt")
        a.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            dest = Path(tmp) / package.NAME
            cache.budget(Path(tmp), a.reserve_gb, 79_000_000)
            record = package.build(a.root, dest, a.seal, a.manifest, a.archive)
            dest.rename(a.folder)
        atomic_json(package.EXPORT, record)
        print(record["model"])
    else:
        if not a.model_sha256 or a.seal or a.manifest:
            p.error("Use --model-sha256 to verify")
        import hf_probe

        with TemporaryDirectory() as temp:
            cache.budget(Path(temp), a.reserve_gb, 79_000_000)
            record = package.check(
                a.folder, a.model_sha256, a.archive, a.checkpoints, hf_probe.skeleton, a.original
            )
        record.update(script=digest(Path(__file__)), probe=digest(Path(hf_probe.__file__)))
        league.ensure(package.AUDIT, record, verify=a.verify)
        print(digest(package.AUDIT), len(record["operators"]), record["recovery"]["predictions"])


if __name__ == "__main__":
    main()
