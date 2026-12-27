"""Audit which validation labels the 120B model reproduces given the true prefixes."""

import argparse
from pathlib import Path

from atompile.snapshot import Snapshot
from nanollm.rival import game, league
from nanollm.workshop import assess, imitation, publication, study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("predict", "measure", "verify"))
    cli.add_argument("--training", type=Path, default=study.ROOT)
    cli.add_argument("--rivals", type=Path, default=game.RUNS)
    cli.add_argument("--evidence", type=Path, default=imitation.EVIDENCE)
    cli.add_argument("--report", type=Path, default=imitation.REPORT)
    cli.add_argument("--guard-service", action="store_true")
    cli.add_argument("--dataset", type=Path, default=Path("artifacts/experiments/rivals"))
    cli.add_argument("--model", type=Path, default=publication.STAGE)
    cli.add_argument("--dataset-sha256")
    cli.add_argument("--model-sha256")
    a = cli.parse_args()
    portable = bool(a.dataset_sha256 or a.model_sha256)
    if portable and (not a.dataset_sha256 or not a.model_sha256 or a.stage != "verify"):
        cli.error("Use verify with both public manifest digests")
    if a.stage == "predict":
        from nanollm.workshop import blocks

        with blocks.Guard(mib=3840, reserve=6_000_000_000, local=a.guard_service) as check:
            result = imitation.predict(a.training, a.rivals / "training", check)
            league.store(a.evidence, result)
            print(blocks.stats())
        return
    if portable:
        publication.check_bundle(a.model, a.model_sha256)
        origin = publication.load(a.model / "selection.json")["models"]
        selected = publication.load(a.model / "supervised.json")
        points = imitation.published(Snapshot(a.dataset, sha256=a.dataset_sha256))
    else:
        origin, _ = assess.preparation(a.training, load=False)
        selected = publication.load(a.training / "supervised/supervised.json")
        points = imitation.measured(a.rivals)
    report = imitation.analysis(league.restore(a.evidence), points, selected, origin)
    league.ensure(a.report, report, verify=a.stage == "verify")
    for name, stats in report["results"].items():
        print(name, {k: (v["complete"], v["n"]) for k, v in stats.items()})


if __name__ == "__main__":
    main()
