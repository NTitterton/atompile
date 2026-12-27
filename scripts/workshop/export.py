"""Export a complete set of repair models. Check the factors with PEFT, without base weights."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.workshop import credit, credit_publication, episodes, reset_publication, study
from nanollm.workshop import publication as pub


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    bundle = p.add_mutually_exclusive_group()
    bundle.add_argument("--reset", action="store_true", help="Export the two-round reset policy")
    bundle.add_argument("--credit", action="store_true", help="Export Random, Gain and Preference")
    p.add_argument("--root", type=Path)
    p.add_argument("--folder", type=Path, default=None)
    p.add_argument("--receipt", type=Path, default=None)
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--selection-sha256")
    p.add_argument("--model-sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    package, run = (pub, study.ROOT)
    if a.credit:
        package, run = credit_publication, credit.ROOT
    if a.reset:
        package, run = reset_publication, episodes.ROOT
    a.root = a.root or run
    a.folder = a.folder or package.STAGE
    a.receipt = a.receipt or package.RECEIPT
    a.report = a.report or package.CHECK
    if a.action == "build":
        if not a.selection_sha256 or a.model_sha256 or a.verify:
            p.error("Supply --selection-sha256 from the frozen deployment")
        if any(v.exists() or v.is_symlink() for v in (a.receipt, a.folder)):
            p.error("Use a new folder and receipt")
        a.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            stage = Path(tmp) / package.NAME
            result = package.build(a.root, stage, a.selection_sha256)
            stage.rename(a.folder)
        atomic_json(a.receipt, result)
        print(result["model"]["sha256"])
    else:
        if not a.model_sha256 or a.selection_sha256:
            p.error("Supply --model-sha256 for an independent check")
        note = pub.interoperability(
            a.folder, a.model_sha256, a.report, verify=a.verify, checker=package.check_bundle
        )
        print(note["peft"], note["parameters"], note["max_error"])


if __name__ == "__main__":
    main()
