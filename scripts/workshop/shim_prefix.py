"""Compute or verify a temporary, label-free GPT-OSS prefix for Shims."""

import argparse
from pathlib import Path

from nanollm.posttrain import backbone
from nanollm.workshop import shim_prefix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=["train", "test"])
    p.add_argument(
        "dir", type=Path, help="New private folder for this panel, outside the public data"
    )
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--guard-service", action="store_true")
    p.add_argument(
        "--reserve-gb", type=float, default=10, help="Decimal GB on the cache filesystem"
    )
    args = p.parse_args()
    receipt = shim_prefix.prepare(
        args.panel,
        args.dir,
        args.checkpoints,
        guard=args.guard_service,
        verify=args.verify,
        reserve=args.reserve_gb,
    )
    print(args.panel, receipt["sha256"], receipt["seconds"], receipt["resources"])


if __name__ == "__main__":
    main()
