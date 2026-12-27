"""Generate two repair requests with identical machines, speeds and loads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile.fetch import atomic_json
from nanollm.rival import bench, challenge, checkpoint, game


def run(folder, request, path, sha, trial, verify):
    testers = {
        s: checkpoint.Players.open(path, sha256=sha, seed=s)
        for s in game.settings()["training"]["seeds"]
    }
    record, chosen, first = challenge.select(request, trial, testers)
    record.update(model=sha, machine=chosen["machine"])
    files = {"selected.json": chosen, "uniform.json": first}
    audit = folder / "menu.json"
    if verify:
        challenge.verify(json.loads(audit.read_bytes()), record)
        for key, expected in files.items():
            saved = json.loads((folder / key).read_bytes())
            if saved != expected:
                raise ValueError(f"Different repair request in {key}")
            bench.request(saved)
    else:
        folder.mkdir(exist_ok=False, parents=True)
        atomic_json(audit, record)
        for key, doc in files.items():
            atomic_json(folder / key, doc)
    print(
        "Tester choice", record["choice"], "of", len(record["scores"]), "slots numbered from zero"
    )
    print("Same as uniform control" if chosen == first else "Distinct from uniform control")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--policies", type=Path, default=Path("artifacts/experiments/rival-policies"))
    p.add_argument("--sha256", required=True)
    p.add_argument("--request", type=Path, default=Path("examples/briefs/repair.json"))
    p.add_argument("--trial", type=int, default=761593)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.folder, json.loads(a.request.read_bytes()), a.policies, a.sha256, a.trial, a.verify)


if __name__ == "__main__":
    main()
