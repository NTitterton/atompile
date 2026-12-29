"""Train all three designer pairs on one of two precommitted answer encodings."""

import argparse
from pathlib import Path

from nanollm.workshop import combination_fit as q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_mutually_exclusive_group(required=True)
    for key in ("fit", "record", "verify"):
        op.add_argument("--" + key, action="store_true")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--order", choices=q.b.q.ORDERS, required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--feedback", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--checkpoints", type=Path, default=q.r.backbone.CHECKPOINTS)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    a = parser.parse_args()
    if a.fit != bool(a.cache):
        parser.error("Pass --cache with --fit only")
    data = q.inputs(a.root, a.order, a.tokens, a.feedback, a.checkpoints)
    if a.fit:
        q.train(a.output, data, a.cache, a.checkpoints, guard=a.guard_service, reserve=a.reserve_gb)
        return
    path = q.OUTPUT[a.order]
    q.r.cache.budget(path.parent, a.reserve_gb, 2_000_000)
    with q.r.league.lock(a.output, verify=True):
        result = q.report(a.output, data)
    q.r.league.ensure(path, result, verify=a.verify)
    print(a.order, q.digest(path))


if __name__ == "__main__":
    main()
