"""Test the 17 markers on every prompt or prefill the fixed training states."""

import argparse
from pathlib import Path

from nanollm.workshop import launch_prefix as enc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("tokens", "train"))
    p.add_argument("--checkpoints", type=Path, default=enc.backbone.CHECKPOINTS)
    p.add_argument("--cache", type=Path)
    p.add_argument("--plan")
    p.add_argument("--inputs")
    p.add_argument("--tokens")
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.phase == "tokens":
        if a.tokens or a.cache or not a.plan or not a.inputs:
            p.error("Give just the split plan and measured input receipts")
        enc.tokens(a.plan, a.inputs, a.checkpoints, a.verify)
    else:
        if not a.cache or not a.tokens or a.plan or a.inputs:
            p.error("Give the training cache path and token receipt")
        info = enc.precompute(
            a.cache,
            a.checkpoints,
            a.tokens,
            reserve=a.reserve_gb,
            guard=a.guard_service,
            verify=a.verify,
        )
        print(info["sha256"], info["seconds"], flush=True)


if __name__ == "__main__":
    main()
