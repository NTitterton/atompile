"""Run the four matched placement and feedback permutations in physical cut order."""

import argparse
from pathlib import Path

from nanollm.workshop import probe_swaps as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, default=study.p.backbone.CHECKPOINTS)
    phase = p.add_subparsers(dest="phase", required=True)
    for name in ("tokens", "play", "seal"):
        run = phase.add_parser(name)
        run.add_argument("--reserve-gb", type=float, default=10)
        if name != "tokens":
            run.add_argument("--folder", type=Path, default=study.pack.STAGE)
            run.add_argument("--model", required=True, help="Adapter manifest SHA-256")
            run.add_argument("--tokens", required=True, help="Swap prompt ledger SHA-256")
            run.add_argument("--output", type=Path, required=True)
        if name == "play":
            run.add_argument("--guard-service", action="store_true")
        else:
            mode = run.add_mutually_exclusive_group(required=True)
            mode.add_argument("--record", action="store_true")
            mode.add_argument("--verify", action="store_true")
        if name == "seal":
            run.add_argument("--repeat", type=Path, required=True)
    a = p.parse_args()
    if a.phase == "tokens":
        study.p.cache.budget(study.TOKENS.parent, a.reserve_gb, 500_000)
        print(study.tokens(a.checkpoints, a.verify))
    elif a.phase == "play":
        study.play(
            a.checkpoints, a.folder, a.model, a.tokens, a.output, a.reserve_gb, a.guard_service
        )
    else:
        study.p.cache.budget(study.PICKS.parent, a.reserve_gb, 27_000_000)
        print(
            study.record(a.checkpoints, a.folder, a.model, a.tokens, (a.output, a.repeat), a.verify)
        )


if __name__ == "__main__":
    main()
