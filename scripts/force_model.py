"""A validation-locked force study independent of the mechanical policy experiment."""

import argparse
from pathlib import Path

from nanollm.directions import study
from nanollm.posttrain.continuation import Plan, options

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("mode", choices=("cache", "fit", "lock", "cache-test", "test"))
    p.add_argument("--diagnostic", type=Path, default=Path("runs/steps"))
    p.add_argument("--study", type=Path, default=Path("runs/direction"))
    p.add_argument("--experiment", type=Path, default=Path("configs/direction.json"))
    p.add_argument("--questions", type=Path, default=Path("artifacts/atompile/direction"))
    p.add_argument("--adapter", type=Path, default=Path("artifacts/models/nanollm-force"))
    p.add_argument("--reserve-gb", type=int, default=850)
    a = p.parse_args()
    model = Plan.make(a)
    if a.mode == "fit":
        study.fit(model, a)
    elif a.mode == "lock":
        print(study.lock(model, a, create=True))
    elif a.mode == "test":
        study.test_model(model, a)
    else:
        study.cache(model, a, test=a.mode == "cache-test")
