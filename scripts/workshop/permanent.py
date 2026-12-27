"""Select one permanent gear assembly from GPT-OSS self-play and evaluate it without further edits."""

import argparse
from contextlib import nullcontext
from pathlib import Path

from nanollm.rival import endurance, league
from nanollm.rival import evaluation as ev
from nanollm.workshop import permanent as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=(*study.SEARCH, "select", *study.PANELS))
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--selection", type=Path, default=study.SEAL)
    p.add_argument("--sha256")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reserve-gb", type=float, default=48)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    stage = a.action
    if bool(a.sha256) != (stage in study.PANELS):
        p.error("Supply the selection digest only for evaluation")
    if stage == "select":
        if a.offset or a.stop is not None:
            p.error("Cannot select on a partial panel")
        with league.lock(a.root, verify=True):
            ev.publish(a.selection, study.selection(a.root), verify_only=a.verify)
        return
    if stage == "nominate":
        spec = study.first()
    elif stage == "adjust":
        spec = study.second(study.pick(a.root, study.first()))
    else:
        spec = study.panel(stage, study.locked(a.selection, a.sha256))
    folder = study.directory(a.root, stage)
    mode = study.mode(stage)
    # The endurance evaluator takes its own directory lock. Acquiring it twice
    # via separate descriptors makes a single writer contend with itself.
    with nullcontext() if mode == "endurance" else league.lock(folder / mode, verify=a.verify):
        endurance.assess(
            folder,
            mode,
            spec,
            a.workers,
            verify_only=a.verify,
            offset=a.offset,
            stop=a.stop,
            reserve=a.reserve_gb,
        )


if __name__ == "__main__":
    main()
