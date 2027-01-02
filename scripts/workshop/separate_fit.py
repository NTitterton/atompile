"""Train and audit the GPT-OSS-120B players with independent continuations."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import cache
from nanollm.workshop import separate_fit as run
from nanollm.workshop.indexed_fields import write_once


def main():
    o = run.o
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "train", "record", "verify"))
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--probe")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    parser.add_argument("--output-reserve-gb", type=float, default=10.0)
    parser.add_argument("--guard", action="store_true")
    a = parser.parse_args()
    if a.output.is_symlink():
        parser.error("Use a real folder")

    if a.phase != "preflight" and not a.probe:
        parser.error("Use --probe to bind the 36-layer check")
    context = run.manifest(a.tokens, a.probe, a.checkpoints)
    if a.phase == "train":
        run.train(a.output, context, a.checkpoints, reserve=a.reserve_gb, guard=a.guard)
    elif a.phase == "preflight":
        run.preflight(context)
    else:
        verify = a.phase == "verify"
        if o.FIT.is_symlink() or o.FIT.exists() != verify:
            parser.error("Use record on fresh output or verify on a finished report")
        receipt = run.audited(a.output, context)
        body = run.d.encode(receipt)
        if len(body) > run.d.LIMIT:
            raise ValueError("Oversized fit report")
        cache.budget(o.FIT.parent, a.output_reserve_gb, len(body) * 2)
        write_once(o.FIT, body, verify)
        print(
            o.FIT, digest(o.FIT), receipt["steps"], receipt["rows"], receipt["adapters"], flush=True
        )


if __name__ == "__main__":
    main()
