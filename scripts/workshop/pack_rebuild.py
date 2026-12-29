"""Build or independently replay the Rebuild games and decisions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile import shim_game
from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import cache
from nanollm.workshop import rebuild as r
from nanollm.workshop import rebuild_archive as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--sha256", help="Manifest hash for replay")
    p.add_argument(
        "--shims",
        type=Path,
        default=shim_game.DIRECTORY,
        help="Original Shims games/train and measurements/train",
    )
    p.add_argument("--root", type=Path, default=r.ROOT)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        if (
            a.sha256
            or a.verify
            or any(v.exists() or v.is_symlink() for v in (a.folder, data.RECEIPT))
        ):
            p.error("Use a fresh release and receipt location")
        a.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            cache.budget(Path(tmp), a.reserve_gb, 120_000_000)
            staged = Path(tmp) / data.NAME
            info = data.prepare(staged, a.root, a.shims)
            staged.rename(a.folder)
        atomic_json(data.RECEIPT, info)
        print(info["sha256"])
    else:
        if not a.sha256:
            p.error("Supply the manifest --sha256")
        with TemporaryDirectory() as tmp:
            cache.budget(Path(tmp), a.reserve_gb, 70_000_000)
            proof = data.check(a.folder, a.sha256, Path(tmp) / "evidence", a.shims)
        league.ensure(data.PROOF, proof, verify=a.verify)
        print(proof["counts"])


if __name__ == "__main__":
    main()
