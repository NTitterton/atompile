"""Audit a training run without opening any evaluation outcomes or using a GPU."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import protected_trials as io
from nanollm.workshop import support_audit as audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify", "preflight"))
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    if args.phase == "preflight":
        plan, doc, bank, targets, codec = audit.run.manifest(args.tokens, args.checkpoints)
        for i, _, entry in audit.run.enc.chunks(codec, plan["tokenizer"], bank, "train"):
            if entry != doc["groups"]["train"][str(i)]:
                parser.error("Unexpected token rows")
        table = audit.a.lessons(bank, targets)
        if len(table.margin) != plan["contexts"]:
            parser.error("Different number of contexts")
        print(plan["model"], plan["revision"], len(bank), audit.p.PIN)
        return
    verify = args.phase == "verify"
    path = audit.p.FIT
    if path.is_symlink() or path.exists() != verify or not args.output or not args.scores:
        parser.error("Specify both training directories. Use record only on a new receipt.")
    result = audit.checked(args.output, args.scores, args.tokens, args.checkpoints)
    io.search.src.write_once(path, io.encode(result), verify)
    print(path, digest(path), result["steps"], result["error"], result["gradient_error"])


if __name__ == "__main__":
    main()
