"""Pin the two dictionaries before materializing a shared GPT-OSS instruction."""

import argparse
from pathlib import Path

from nanollm.rival import league
from nanollm.workshop import single_prefix as p


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("tokens", "train", "test"))
    cli.add_argument("--checkpoints", type=Path, required=True)
    cli.add_argument("--tokens")
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--reserve-gb", type=float, default=12)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.action == "tokens":
        if args.cache or args.tokens:
            cli.error("Use --cache and --tokens only for prefill")
        doc = p.receipt(args.checkpoints)
        if not args.verify and (p.TOKENS.exists() or p.TOKENS.is_symlink()):
            cli.error("Need a fresh token receipt")
        league.ensure(p.TOKENS, doc, verify=args.verify)
        print(doc["shared_descriptions"], doc["known_entries"], p.digest(p.TOKENS))
        return
    if not args.cache or not args.tokens:
        cli.error("Use --cache and --tokens")
    out = p.compute(
        args.checkpoints,
        args.action,
        args.tokens,
        args.cache,
        reserve=args.reserve_gb,
        verify=args.verify,
    )
    print(out["sha256"], out["seconds"], out["differences"], flush=True)


if __name__ == "__main__":
    main()
