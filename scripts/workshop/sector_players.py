"""Fit the two Sectors roles and freeze their responses before any test measurement."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain import backbone
from nanollm.rival import league
from nanollm.workshop import sector_fit as f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "propose"))
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--cache", type=Path, help="Verified prefix for training only")
    p.add_argument("--guard-service", action="store_true")
    p.add_argument(
        "--verify", action="store_true", help="Check saved training and decision evidence on CPU"
    )
    a = p.parse_args()
    root, ck = f.data.ROOT, a.checkpoints
    if a.stage != "fit" and a.cache:
        p.error("Do not use training states for inference")
    options = dict(guard=a.guard_service, reserve=a.reserve_gb)
    train = f.training()
    if a.stage == "fit" and not a.verify:
        f.train(root, train, ck, precomputed=a.cache, **options)
    report = f.audit_fit(root / "models", train, ck)
    league.ensure(f.data.FIT, report, verify=a.verify or a.stage != "fit")
    print(f.data.FIT, digest(f.data.FIT), flush=True)
    if a.stage == "propose":
        obs = f.observations()
        if not a.verify:
            f.predict(root, obs, ck, **options)
        choices = f.proposals(root / "predict", train, obs, ck)
        league.ensure(f.data.CHOICES, choices, verify=a.verify)
        f.data.seal("test", digest(f.data.CHOICES))
        print(f.data.CHOICES, digest(f.data.CHOICES))


if __name__ == "__main__":
    main()
