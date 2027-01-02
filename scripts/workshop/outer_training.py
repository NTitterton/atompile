"""Train and audit the matched GPT-OSS-120B neighborhood presentations."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import cache
from nanollm.workshop import outer_training as run
from nanollm.workshop.indexed_fields import write_once


def main():
    o = run.o
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "train", "record", "verify"))
    parser.add_argument("--view", choices=o.VIEWS)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--fine", required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    parser.add_argument("--output-reserve-gb", type=float, default=10.0)
    parser.add_argument("--guard", action="store_true")
    a = parser.parse_args()
    if bool(a.view) != (a.phase == "train"):
        parser.error("Give --view for training only")
    if a.output.is_symlink():
        parser.error("Use a real folder")

    def prepare(view):
        return run.manifest(view, a.tokens, a.questions, a.fine, a.checkpoints)

    if a.phase == "train":
        run.train(a.output, prepare(a.view), a.checkpoints, reserve=a.reserve_gb, guard=a.guard)
    elif a.phase == "preflight":
        for view in o.VIEWS:
            run.preflight(prepare(view))
    else:
        verify = a.phase == "verify"
        if o.FIT.is_symlink() or o.FIT.exists() != verify:
            parser.error("Use record on fresh output or verify on a finished report")
        receipt = run.pair({v: run.audited(a.output, prepare(v)) for v in o.VIEWS})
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
