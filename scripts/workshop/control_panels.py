"""Validate candidate sets, freeze the choices and compare the selected machines."""

import argparse
from contextlib import nullcontext
from pathlib import Path

from nanollm.rival import endurance, evaluation, league
from nanollm.workshop import control_panels as study
from nanollm.workshop import designer_control


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("validation", "select", *study.PANELS, "measure"))
    p.add_argument("--root", type=Path, default=designer_control.ROOT / "panels")
    p.add_argument("--sha256")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.sha256) != (a.stage not in ("validation", "select")):
        p.error("Only held-out tests and analysis require the published selection digest")
    if a.stage == "select":
        evaluation.publish(study.SEAL, study.selection(a.root), verify_only=a.verify)
        return
    if a.stage == "measure":
        result = study.measure(a.root, a.sha256)
        evaluation.publish(study.OUT, result, verify_only=a.verify)
        print(result["primary"])
        return
    spec = (
        study.validation()
        if a.stage == "validation"
        else study.panel(a.stage, study.locked(a.root, a.sha256))
    )
    with (
        nullcontext() if a.stage == "endurance" else league.lock(a.root / a.stage, verify=a.verify)
    ):
        endurance.assess(
            a.root, a.stage, spec, a.workers, verify_only=a.verify, reserve=a.reserve_gb
        )


if __name__ == "__main__":
    main()
