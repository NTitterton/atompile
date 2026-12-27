"""Export Rivals and verify or restore the complete training and test records."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json, digest
from nanollm.rival import game, league
from nanollm.rival import package as pkg


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "audit", "recover"))
    cli.add_argument("--root", type=Path, default=game.RUNS)
    cli.add_argument("--folder", type=Path, default=pkg.ROOT)
    cli.add_argument("--receipt", type=Path, default=pkg.RECEIPT)
    cli.add_argument("--report", type=Path, default=pkg.CHECK)
    cli.add_argument("--dataset-sha256")
    cli.add_argument("--model-sha256")
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    if a.action == "build":
        if a.verify or a.dataset_sha256 or a.model_sha256:
            cli.error("Use audit and both manifest hashes to check a build")
        a.folder.mkdir(parents=True, exist_ok=True)
        targets = [a.folder / pkg.DATA, a.folder / pkg.MODEL]
        if any(p.exists() or p.is_symlink() for p in [a.receipt, *targets]):
            cli.error("Choose a fresh staging area")
        with TemporaryDirectory(dir=a.folder) as tmp:
            base = Path(tmp)
            data = pkg.prepare(base, a.root)
            for target in targets:
                (base / target.name).rename(target)
        atomic_json(a.receipt, data)
        print("Dataset", data["dataset"]["sha256"])
        print("Policies", data["policies"]["sha256"])
        return
    if not a.dataset_sha256 or not a.model_sha256:
        cli.error("Supply both manifest hashes for verification or restoration")

    def restore(dest):
        return pkg.recover(a.folder, dest, data_sha=a.dataset_sha256, model_sha=a.model_sha256)

    if a.action == "recover":
        if a.verify or a.root.exists() or a.root.is_symlink():
            cli.error("Choose a fresh --root to recover a verified copy")
        a.root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=a.root.parent) as tmp:
            path = Path(tmp) / "recovered"
            note = restore(path)
            path.rename(a.root)
        print(note["counts"])
        return
    with TemporaryDirectory() as tmp:
        note = restore(Path(tmp) / "audit")
    league.ensure(a.report, note, verify=a.verify)
    print(digest(a.report), note["counts"])


if __name__ == "__main__":
    main()
