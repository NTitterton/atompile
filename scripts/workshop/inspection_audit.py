"""Audit a training run without opening the evaluation set or using a GPU."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import inspection_audit as audit
from nanollm.workshop import protected_trials as io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify", "preflight"))
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    if args.phase == "preflight":
        plan, doc, bank, codec = audit.run.manifest(args.tokens, args.checkpoints)
        for i, _, entry in audit.run.enc.chunks(
            codec, plan["tokenizer"], bank.words, bank.observed, "train"
        ):
            if entry != doc["groups"][str(i)]:
                parser.error("Unexpected token rows")
        print(plan["model"], plan["revision"], len(bank.words), audit.p.game.stamp(plan))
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
