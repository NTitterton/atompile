"""Export or verify the GPT-OSS selector using the released training and test tables."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json, digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import drive_package as package
from nanollm.workshop import drive_selection as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--root", type=Path, default=data.ROOT)
    p.add_argument("--folder", type=Path, default=package.STAGE)
    p.add_argument("--report", type=Path)
    p.add_argument("--selection")
    p.add_argument("--choices")
    p.add_argument("--manifest", help="SHA-256 of the Two Drives dataset manifest.")
    p.add_argument("--model-sha256", help="SHA-256 of the drive selector adapter manifest.")
    p.add_argument("--archive", type=Path, default=Path("artifacts/experiments/two-drives"))
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        report = a.report or package.RECEIPT
        if not all([a.selection, a.choices, a.manifest]) or a.model_sha256 or a.verify:
            p.error("Use --selection, --choices and --manifest together to export")
        if any(path.exists() or path.is_symlink() for path in (a.folder, report)):
            p.error("Use a fresh export folder and report")
        a.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            dest = Path(tmp) / package.NAME
            output = package.build(a.root, dest, a.selection, a.choices, a.manifest)
            dest.rename(a.folder)
        atomic_json(report, output)
        print(output["model"])
        return
    if not a.model_sha256 or any([a.selection, a.choices, a.manifest]):
        p.error("Use --model-sha256 to audit the released weights")
    import hf_probe

    audit = package.audit(a.folder, a.model_sha256, a.archive, a.checkpoints, hf_probe.skeleton)
    audit.update(script=digest(Path(__file__)), probe=digest(Path(hf_probe.__file__)))
    report = a.report or package.AUDIT
    league.ensure(report, audit, verify=a.verify)
    print(digest(report), audit["peft"], audit["recovery"]["predictions"])


if __name__ == "__main__":
    main()
