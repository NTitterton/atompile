"""Measure the opening, propose once with each adapter, and compare all proposals at 5 fs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nanollm.posttrain import backbone, text
from nanollm.rival import evaluation as ev
from nanollm.workshop import motor_game as g
from nanollm.workshop import motor_live as live
from nanollm.workshop import motor_panels as panels
from nanollm.workshop import study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("readings", "predict", "commit", "test", "measure"))
    p.add_argument("--root", type=Path, default=live.ROOT)
    p.add_argument("--training", type=Path, default=study.ROOT)
    p.add_argument("--motor", type=Path, default=g.ROOT)
    p.add_argument("--workers", type=int, choices=range(1, 33), default=3)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--stop", type=int)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--tokens", action="store_true")
    p.add_argument("--contacts", action="store_true")
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--sha256")
    a = p.parse_args()
    cuda = a.stage == "predict" and not a.verify
    if (
        bool(a.sha256) != (a.stage in ("test", "measure"))
        or not 1 <= a.reserve_gb <= 100000
        or a.guard_service
        and not cuda
    ):
        p.error("Test and measure need a published commitment. Guard only fresh inference.")
    if (a.stop is not None or a.contacts) and a.stage not in ("readings", "test"):
        p.error("Use --stop and --contacts with readings or test")
    if a.tokens and not (a.stage == "predict" and a.verify):
        p.error("Use --tokens with predict --verify")
    if a.stage == "commit":
        ev.publish(live.SEAL, live.proposals(a.root), verify_only=a.verify)
    elif a.stage == "measure":
        results = live.measure(a.root, a.sha256)
        ev.publish(live.REPORT, results, verify_only=a.verify)
        print(results["comparison"])
    elif a.stage == "predict":
        codec = text.Encoding("gpt-oss") if cuda or a.tokens else None
        if not cuda:
            live.proposals(a.root, codec=codec)
            return
        from nanollm.workshop import blocks

        factors = live.weights(a.training, a.motor)
        with blocks.Guard(mib=3840, reserve=6_000_000_000, local=a.guard_service) as check:
            net = blocks.Weights(backbone.checkpoint("gpt-oss"))
            respond = live.assess.decoder(net, codec, check, factors)
            live.proposals(a.root, respond=respond, codec=codec, reserve=a.reserve_gb)
            print(blocks.stats())
    else:
        schedule = (
            live.readings() if a.stage == "readings" else live.plan(live.locked(a.root, a.sha256))
        )
        with ThreadPoolExecutor(a.workers) as pool:
            result = panels.collect(
                a.root,
                schedule,
                pool=None if a.verify else pool,
                reserve=a.reserve_gb,
                stop=a.stop,
                contacts=a.contacts,
            )
            if result is not None:
                print(a.stage, result[0]["launches"], result[0]["receipts"])


if __name__ == "__main__":
    main()
