"""Verify xTB single-point menus and prepare an independent PBE transfer diagnostic."""

import argparse
from pathlib import Path

from atompile import contact, curriculum, steps
from atompile.fetch import atomic_json, digest

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--dest", type=Path, default=Path("runs/steps"))
    p.add_argument("--report", type=Path, default=Path("reports/step-energies.json"))
    a = p.parse_args()
    index = contact.load(a.root / "inputs/index.json")
    frames = {
        method: {
            k: contact.read_one(a.root, index, k, method)[0] for k in contact.keyset() if "-2-" in k
        }
        for method in ("xtb", contact.PBE)
    }
    _, summary = steps.run(frames["xtb"], a.dest)
    cases = list(frames[contact.PBE].values())
    book = a.dest / "questions.json"
    if not book.exists():
        docs = {}
        for name, rows in steps.fragment_examples(cases).items():
            path = a.dest / (name + ".parquet")
            curriculum.write(rows, path)
            docs[name] = digest(path)
        atomic_json(book, docs)
    summary["questions"] = steps.check_questions(a.dest, cases)
    summary["measurements_sha256"] = {
        k: digest(a.dest / (k + ".json")) for k in sorted(frames["xtb"])
    }
    atomic_json(a.report, summary)
    print(summary)
