"""Check every digit continuation before computing the two sets of frozen features."""

import argparse
from pathlib import Path

from nanollm.workshop import combination_queries as q


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["tokens", "cache"])
    g = p.add_mutually_exclusive_group(required=True)
    for op in ("record", "verify"):
        g.add_argument("--" + op, action="store_true")
    p.add_argument("--order", choices=q.q.ORDERS)
    p.add_argument("--feedback", required=True)
    p.add_argument("--tokens")
    p.add_argument("--cache", type=Path)
    p.add_argument("--checkpoints", type=Path, default=q.enc.backbone.CHECKPOINTS)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--guard-service", action="store_true")
    a = p.parse_args()
    if a.phase == "tokens":
        if a.cache or a.tokens or a.order or a.guard_service:
            p.error("Check both training sets together without storing features")
        q.enc.cache.budget(q.TOKENS.parent, a.reserve_gb, 1_000_000)
        q.audit(a.feedback, a.checkpoints, a.record)
        return
    if not a.order or not a.cache or not a.tokens:
        p.error("Specify an order, cache path and token receipt")
    note = q.precompute(
        a.cache,
        a.order,
        a.tokens,
        a.feedback,
        a.checkpoints,
        reserve=a.reserve_gb,
        guard=a.guard_service,
        verify=a.verify,
    )
    print(a.order, note["sha256"], flush=True)


if __name__ == "__main__":
    main()
