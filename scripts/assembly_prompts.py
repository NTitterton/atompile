"""Freeze atom-editing reference observations before fitting or testing."""

import argparse
from pathlib import Path

from nanollm.synthesis import questions, space, teachers

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/synthesis.json"))
    p.add_argument("--root", type=Path, default=Path("runs/synthesis"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--roles", nargs="+", choices=questions.ROLES, default=list(questions.ROLES[:-1])
    )
    args = p.parse_args()
    cfg = teachers.load(args.config)
    domain = space.Domain()
    for role in args.roles:
        lock = None
        if role == "test":
            from nanollm.synthesis.select import verify

            verify(args.root, cfg)
            lock = args.root / "locked.json"
        folder = args.root / "questions"
        questions.freeze(
            cfg, domain, folder, args.root / "teachers", role, jobs=args.workers, lock=lock
        )
        questions.read(cfg, domain, folder, role, lock=lock)
