"""Use an exclusive GPU to keep the native 120B checkpoint resident during repairs."""

import argparse
from concurrent.futures import ThreadPoolExecutor

from nanollm.posttrain import backbone, text
from nanollm.rival import league
from nanollm.workshop import assess, blocks, cache, contest, resident, study, supervised, withhold


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("play", "compare", "blind", "replay"))
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--reserve-gb", type=float, default=10.0)
    cli.add_argument("--cap-gib", type=int, default=76)
    cli.add_argument("--rounds", type=int)
    cli.add_argument(
        "--compare-first",
        action="store_true",
        help="Repeat the first streaming round before resuming",
    )
    a = cli.parse_args()
    if not 1 <= a.workers <= 32 or not 1 <= a.reserve_gb <= 1e5 or not 68 <= a.cap_gib <= 96:
        cli.error("Check CPU count, disk reserve and GPU memory cap")
    if a.stage in ("compare", "blind") and (a.rounds is not None or a.compare_first):
        cli.error("Only play and replay take round options")
    if a.rounds is not None and not 1 <= a.rounds <= contest.cfg()["rounds"]:
        cli.error("Invalid number of rounds")
    with (
        blocks.Guard(mib=a.cap_gib * 1024, reserve=8_000_000_000, local=False) as check,
        ThreadPoolExecutor(a.workers) as pool,
    ):
        net = resident.Resident(backbone.checkpoint("gpt-oss"))
        codec = text.Encoding("gpt-oss")
        if a.stage in ("play", "replay"):
            sft, folder = study.ROOT / "supervised", study.ROOT / "league"
            verify = a.stage == "replay"
            with league.lock(sft, verify=True), league.lock(folder, verify=verify):
                anchor = supervised.chosen(sft)
                if a.compare_first:
                    resident.first_round(folder, anchor, net, codec, check)
                contest.train(
                    folder,
                    anchor,
                    pool=None if verify else pool,
                    net=net,
                    codec=codec,
                    check=check,
                    limit=a.rounds,
                    reserve=a.reserve_gb,
                    recompute=verify,
                )
        else:
            origin, weights = assess.preparation(study.ROOT, load=True)
            respond = assess.decoder(net, codec, check, weights)
            blind = a.stage == "blind"
            root = withhold.ROOT if blind else assess.ROOT
            with league.lock(root, verify=False):
                for indices in withhold.groups() if blind else assess.batches():
                    cache.budget(root, a.reserve_gb, 8_000_000)
                    if blind:
                        withhold.answers(root, indices, origin, respond)
                    else:
                        assess.repairs(root, indices, origin, pool, respond)
                    print(a.stage, "checked through", indices[-1] + 1, blocks.stats(), flush=True)
        print(blocks.stats())


if __name__ == "__main__":
    main()
