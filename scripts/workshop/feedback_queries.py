"""Check Load Feedback training prompts and cache the frozen hidden states."""

import argparse
from pathlib import Path

from nanollm.workshop import feedback_queries as q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["tokens", "prefix"])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--tokens")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    a = parser.parse_args()
    if a.action == "tokens":
        if a.cache or a.tokens:
            parser.error("Token check needs no previous output")
        q.enc.cache.budget(q.TOKENS.parent, a.reserve_gb, 1_000_000)
        q.record(a.checkpoints, a.verify)
        print(q.TOKENS, q.digest(q.TOKENS))
    else:
        if not a.cache or not a.tokens:
            parser.error("Provide --cache and --tokens")
        info = q.precompute(
            a.cache,
            a.tokens,
            a.checkpoints,
            reserve=a.reserve_gb,
            guard=a.guard_service,
            verify=a.verify,
        )
        print(info["sha256"], info["seconds"])


if __name__ == "__main__":
    main()
