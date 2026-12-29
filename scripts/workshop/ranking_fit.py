"""Fit and check one edit scorer, then collect both fitted views before evaluation."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import ranking_fit as r


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, default=r.backbone.CHECKPOINTS)
    p.add_argument("--cache", type=Path)
    p.add_argument("--view", choices=[*r.rank.VIEWS, "joint"], required=True)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--guard-service", action="store_true")
    stage = p.add_mutually_exclusive_group(required=True)
    stage.add_argument("--record", action="store_true")
    stage.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if (a.view != "joint" and a.record) != bool(a.cache):
        p.error("Pass a frozen activation cache only to fit a new scorer")
    rows = r.p.training()
    if a.view == "joint":
        path = r.k.FIT
        note = r.summary(a.root, rows, a.checkpoints)
    else:
        data = r.inputs(rows, a.view, a.checkpoints)
        folder = a.root / a.view
        if a.record:
            r.train(
                folder, data, a.cache, a.checkpoints, guard=a.guard_service, reserve=a.reserve_gb
            )
        with r.league.lock(folder, verify=True):
            note = r.check_run(folder, data)
        path = folder / "audit.json"
    r.league.ensure(path, note, verify=a.verify)
    print("fit", a.view, r.digest(path))


if __name__ == "__main__":
    main()
