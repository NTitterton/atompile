"""Choose sibling pairs or fit the preference policy on their exact sampled states."""

import argparse
from pathlib import Path

from atompile.snapshot import Snapshot
from nanollm.posttrain import backbone, text
from nanollm.rival import league
from nanollm.workshop import assess, cache, credit, study
from nanollm.workshop import preferences as pref


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pairs", "fit"))
    p.add_argument("--training", type=Path, default=study.ROOT)
    p.add_argument("--out", type=Path, default=credit.ROOT)
    p.add_argument("--dataset", type=Path, default=Path("artifacts/experiments/repairs"))
    p.add_argument("--dataset-sha256")
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.dataset_sha256:
        if a.stage != "pairs" or not a.verify:
            p.error("Use pairs --verify for a public snapshot")
        data = pref.inventory(pref.published(Snapshot(a.dataset, sha256=a.dataset_sha256)))
        if league.restore(pref.PAIRS) != data:
            raise ValueError("Published trajectory gives different preferences")
        print(data["count"], "pairs")
        return
    origin, _ = assess.preparation(a.training, load=False)
    data = pref.table(a.training, origin, a.verify or a.stage == "fit")
    print("Pairs", data["count"], "across", [len(r) for r in data["rounds"]], flush=True)
    if a.stage == "pairs":
        return
    with league.lock(a.out, verify=a.verify):
        if not a.verify:
            from nanollm.workshop import blocks

            cache.budget(a.out, a.reserve_gb, 80_000_000)
            with blocks.Guard(mib=3840, reserve=6_000_000_000, local=a.guard_service) as check:
                net = blocks.Weights(backbone.checkpoint("gpt-oss"))
                pref.fit(a.training, a.out, origin, data, net, text.Encoding("gpt-oss"), check)
                print(blocks.stats())
        print(pref.chosen(a.training, a.out, origin, data))


if __name__ == "__main__":
    main()
