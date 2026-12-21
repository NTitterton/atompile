"""Continue the selected model with transformer LoRA and simulator self-play."""

import argparse

from nanollm.posttrain.continuation import Plan, options
from nanollm.posttrain.runner import run_training

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("stage", choices=("sft", "rl", "both"))
    p.add_argument("--save-every", type=int, default=24)
    p.add_argument("--max-updates", type=int)
    a = p.parse_args()
    stages = ("sft", "rl") if a.stage == "both" else (a.stage,)
    run_training(Plan.make(a), stages, a.save_every, a.max_updates)
