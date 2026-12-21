"""Use the shared optimizer and exactly the original prompts to test a change of physics."""

import argparse

from nanollm.library import motor_fit
from nanollm.posttrain.continuation import Plan, options

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("mode", choices=["inputs", "fit", "lock", "predict", "verify"])
    args = p.parse_args()
    plan = Plan.make(args)
    study, constant = motor_fit.training(plan, "cuda" if args.mode == "fit" else "cpu")
    print("Fixed indices", constant, flush=True)
    if args.mode == "inputs":
        raise SystemExit(0)
    lock = study.fit(plan) if args.mode == "fit" else study.lock(create=args.mode == "lock")
    print("Powered selection", lock["recommended"], lock["alternatives"], flush=True)
    if args.mode == "predict":
        motor_fit.predict(plan, study, constant, lock)
    if args.mode in ("predict", "verify"):
        motor_fit.check(study, constant, lock)
