"""Export the two trained repair models. Check the factors with PEFT, without base weights."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.workshop import publication as pub
from nanollm.workshop import study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--folder", type=Path, default=pub.STAGE)
    p.add_argument("--receipt", type=Path, default=pub.RECEIPT)
    p.add_argument("--report", type=Path, default=pub.CHECK)
    p.add_argument("--selection-sha256")
    p.add_argument("--model-sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        if not a.selection_sha256 or a.model_sha256 or a.verify:
            p.error("Supply --selection-sha256 from the frozen deployment")
        if any(v.exists() or v.is_symlink() for v in (a.receipt, a.folder)):
            p.error("Use a new folder and receipt")
        a.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=a.folder.parent) as tmp:
            stage = Path(tmp) / pub.NAME
            result = pub.build(a.root, stage, a.selection_sha256)
            stage.rename(a.folder)
        atomic_json(a.receipt, result)
        print(result["model"]["sha256"])
    else:
        if not a.model_sha256 or a.selection_sha256:
            p.error("Supply --model-sha256 for an independent check")
        note = pub.interoperability(a.folder, a.model_sha256, a.report, verify=a.verify)
        print(note["peft"], note["parameters"], note["max_error"])


if __name__ == "__main__":
    main()
