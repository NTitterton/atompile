"""Build the observations or check prompts for the two information treatments."""

import argparse
from pathlib import Path

from nanollm.workshop import feedback_inputs as f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("singles", "tokens"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    p.add_argument("--root", type=Path)
    p.add_argument("--tables")
    p.add_argument("--inputs")
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    f.q.enc.cache.budget(f.REPORT.parent, a.reserve_gb, 15_000_000)
    if a.stage == "singles":
        if not a.root or not a.tables or a.inputs or a.checkpoints:
            p.error("Use only --root and --tables")
        f.record(a.root, a.tables, verify=a.verify)
    else:
        if not a.inputs or not a.checkpoints or a.tables or a.root:
            p.error("Use only --checkpoints and --inputs")
        f.tokens(a.checkpoints, a.inputs, verify=a.verify)


if __name__ == "__main__":
    main()
