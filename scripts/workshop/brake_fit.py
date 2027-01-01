"""Fit two players on training rows or replay their recorded scores and derivatives on CPU."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import brake_audit as audit
from nanollm.workshop.indexed_fields import write_once

p, run = audit.p, audit.run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "train", "record", "verify"))
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    parser.add_argument("--score-reserve-gb", type=float, default=10.0)
    parser.add_argument("--guard", action="store_true")
    a = parser.parse_args()
    args = (a.output, a.scores, a.tasks, a.tokens, a.checkpoints)
    if a.phase == "train":
        run.train(*args, reserve=a.reserve_gb, raw_reserve=a.score_reserve_gb, guard=a.guard)
        return
    if a.phase == "preflight":
        plan, doc, rows, bank, codec = run.manifest(*args[2:])
        recovered = {
            str(i): v for i, _, v in run.enc.chunks(codec, plan["tokenizer"], rows, "train")
        }
        if recovered != doc["groups"]["train"]:
            raise ValueError("The tokenizer has changed")
        print(plan["model"], p.PIN, len(rows), bank.shape, flush=True)
        return
    verify = a.phase == "verify"
    path = p.FIT
    if path.is_symlink() or path.exists() != verify:
        parser.error("Use record on fresh outputs or verify on existing results")
    receipt = audit.checked(*args)
    payload = p.d.encode(receipt)
    if len(payload) > p.d.LIMIT:
        raise ValueError("Oversized training receipt")
    if not verify:
        run.cache.budget(path.parent, a.reserve_gb, p.d.LIMIT)
    write_once(path, payload, verify)
    print(
        path,
        digest(path),
        receipt["rows"],
        receipt["steps"],
        receipt["adapters"],
        receipt["error"],
        receipt["gradient_error"],
        flush=True,
    )


if __name__ == "__main__":
    main()
