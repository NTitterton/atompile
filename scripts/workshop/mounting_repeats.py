"""Run new training repeats without reading or modifying the Shims policy evaluations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

from nanollm.gears.tournament import fingerprint
from nanollm.workshop import mounting_repeats as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", *study.NEW))
    p.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.stage == "plan":
        for stage in study.NEW:
            spec = study.plan(stage)
            print(stage, spec["mode"], spec["launches"], fingerprint(spec))
        return
    with nullcontext(None) if a.verify else ThreadPoolExecutor(a.workers) as pool:
        info = study.run(a.stage, pool=pool, reserve=a.reserve_gb)
    print(a.stage, info["launches"], info["steps"], fingerprint(info))


if __name__ == "__main__":
    main()
