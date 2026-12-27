"""Start or independently audit a fixed-torque comparison of selected gear designs."""

import argparse
from pathlib import Path

from nanollm.gears.tournament import fingerprint
from nanollm.workshop import constant_motor as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", *study.PANELS))
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--stop", type=int)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--reserve-gb", type=float, default=10.0)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--contacts",
        action="store_true",
        help="Reevaluate all sampled contact states with the direct kernel",
    )
    a = p.parse_args()
    if a.stage == "plan":
        if a.stop or a.verify or a.contacts:
            p.error("Choose a measurement panel first")
        for stage in study.PANELS:
            spec, builds, draws = study.plan(stage)
            print(stage, len(builds) * len(draws) * 4, "launches", fingerprint(spec))
        return
    study.execute(
        a.root,
        a.stage,
        workers=a.workers,
        stop=a.stop,
        verify_only=a.verify,
        reserve=a.reserve_gb,
        contacts=a.contacts,
    )


if __name__ == "__main__":
    main()
