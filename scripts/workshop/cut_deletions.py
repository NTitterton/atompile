"""Freeze self-play, supervised, base and physical proposals before testing loads."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import cut_deletions as model

if __package__:
    from . import four_cuts as catalog
else:
    import four_cuts as catalog

study = model.study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("control", *model.STAGES, "record", "verify", "check"))
    p.add_argument("--plan")
    p.add_argument("--choices")
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--folder", type=Path, default=model.lp.db.SNAPSHOT)
    p.add_argument("--root", type=Path, default=Path("runs/cut-deletions"))
    p.add_argument("--reserve-gb", type=float, default=12)
    a = p.parse_args()
    if a.mode == "check":
        if not a.choices:
            p.error("Specify --choices")
        _, doc = model.locked(a.choices)
    else:
        if not a.plan or a.checkpoints is None:
            p.error("Specify --plan and --checkpoints")
        if a.mode in model.STAGES:
            model.predict(a.mode, a.plan, a.checkpoints, a.folder, a.root, a.reserve_gb)
            return
        if a.mode == "control":
            plan = study.frozen(a.plan)
            codec, prompt = model.context(plan["features"], a.checkpoints)
            model.source(codec, a.folder)
            print(len(prompt["ids"]), len(prompt["ids"][0]), prompt["revision"], model.rules.MODEL)
            return
        doc = model.collect(a.plan, a.checkpoints, a.root)
        catalog.old.op.write_once(study.VOTES, catalog.old.encode(doc), a.mode == "verify")
    print(digest(study.VOTES), len(doc["jobs"]), "nominations", doc["raw"]["hidden"])


if __name__ == "__main__":
    main()
