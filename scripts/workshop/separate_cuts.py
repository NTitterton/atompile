"""Record the separate-marker token layout and test 36-layer equivalence on practice."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import cache
from nanollm.workshop import separate_cuts as lab
from nanollm.workshop.indexed_fields import write_once

policy = lab.policy


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("tokens", "reverse", "check", "probe", "repeat", "inspect"))
    ap.add_argument("--tokens")
    ap.add_argument("--probe")
    ap.add_argument("--checkpoints", type=Path)
    ap.add_argument("--reserve-gb", type=float, default=10)
    ap.add_argument("--guard", action="store_true")
    args = ap.parse_args(argv)
    gpu = args.mode in ("probe", "repeat")
    verify = args.mode in ("reverse", "repeat")
    if (
        bool(args.tokens) != (args.mode != "tokens")
        or bool(args.probe) != (args.mode in ("repeat", "inspect"))
        or bool(args.checkpoints) != (gpu or args.mode in ("tokens", "reverse"))
    ):
        ap.error("Provide the exact pins and model folder for this step")
    if args.tokens:
        token = policy.token_report(args.tokens)
        if token["source"] != lab.source():
            raise ValueError("Changed encoder or kernels")
    if args.probe:
        proof = policy.d.read(policy.PROBE, args.probe)
        policy.validate_probe(proof, token, args.tokens)
    if args.mode in ("check", "inspect"):
        print(policy.TOKENS, args.tokens, token["markers"])
        if args.probe:
            print(policy.PROBE, args.probe, proof["comparison"])
        return
    dest = policy.PROBE if gpu else policy.TOKENS
    if dest.is_symlink() or dest.exists() != verify:
        raise ValueError("Use a new file for the first pass")
    if gpu:
        doc = lab.probe(args.checkpoints, args.tokens, args.guard)
    else:
        doc = lab.encode_all(args.checkpoints, reverse=verify, exhaustive=True)
        policy.validate_tokens(doc)
    raw = policy.d.encode(doc)
    if len(raw) > policy.d.LIMIT:
        raise ValueError("Oversized input report")
    if not verify:
        cache.budget(dest.parent, args.reserve_gb, len(raw))
    write_once(dest, raw, verify)
    print(
        dest,
        digest(dest),
        doc["comparison"] if gpu else (doc["rows"], doc["tokens"], doc["markers"]),
    )


if __name__ == "__main__":
    main()
