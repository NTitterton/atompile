"""Fit Rebuild players, propose one replacement each, then lock the deployments."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from atompile.shim_game import DIRECTORY
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import rebuild as r
from nanollm.workshop import rebuild_fit as players
from nanollm.workshop import rebuild_inputs as inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prefix", "fit", "propose", "retain"))
    parser.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    parser.add_argument(
        "--shims",
        type=Path,
        default=DIRECTORY,
        help="The original games/train table and its pinned manifest",
    )
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument(
        "--cache", type=Path, help="New directory for prefix or verified input for fit"
    )
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument(
        "--verify", action="store_true", help="CPU only. Verify saved policies and decisions."
    )
    a = parser.parse_args()
    root = r.ROOT
    ck = a.checkpoints
    options = dict(guard=a.guard_service, reserve=a.reserve_gb)
    if a.stage == "prefix":
        if a.cache is None:
            parser.error("prefix requires a --cache directory")
        info = players.precompute(a.cache, a.shims, ck, verify=a.verify, **options)
        print("training prefix", info["sha256"], info["plan"]["tokens"]["tokens"])
        return
    if a.stage != "fit" and a.cache is not None:
        parser.error("Only training can use cached states")
    if a.stage == "fit":
        rows = inputs.training(root, a.shims)
        if not a.verify:
            players.train(root, rows, ck, precomputed=a.cache, **options)
        result = players.audit_fit(root / "models", rows, ck)
        file = r.FIT
    else:
        rows = inputs.training(root, a.shims)
        league.ensure(r.FIT, players.audit_fit(root / "models", rows, ck), verify=True)
        draws = inputs.drafts(root)
        if a.stage == "propose" and not a.verify:
            players.predict(root, draws, ck, **options)
        choices = players.proposal(root / "predict", rows, draws, ck)
        if a.stage == "propose":
            file, result = r.CHOICES, choices
        else:
            league.ensure(r.CHOICES, choices, verify=True)
            file, result = r.FINAL, inputs.seal(inputs.screened(root), choices)
    league.ensure(file, result, verify=a.verify)
    print(file, digest(file))


if __name__ == "__main__":
    main()
