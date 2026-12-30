"""Run one blind Best Reply pass or seal both passes and compare to the controls."""

import argparse
from pathlib import Path

from nanollm.workshop import reply_players as m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--play", choices=m.rule.MODES)
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    for name in ("fit", "controls"):
        p.add_argument("--" + name, required=True)
    for name in ("output", "root", "repeat", "checkpoints"):
        p.add_argument("--" + name, type=Path, required=name in ("root", "output"))
    p.add_argument("--guard-service", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    a = p.parse_args()
    if a.root.is_symlink() or a.output.is_symlink():
        p.error("Expected real folders")
    if a.play:
        if not a.checkpoints or a.repeat:
            p.error("Provide --checkpoints for one pass")
        m.predict(
            a.root,
            a.output / a.play,
            a.checkpoints,
            a.fit,
            a.controls,
            a.play,
            reserve=a.reserve_gb,
            guard=a.guard_service,
        )
    else:
        if not a.repeat or a.checkpoints:
            p.error("Provide --repeat for comparison")
        m.r.cache.budget(m.PICKS.parent, a.reserve_gb, 2_000_000)
        m.record(
            [a.output, a.repeat],
            a.fit,
            a.controls,
            a.root / "pair-trial-labels.i64",
            verify=a.verify,
        )


if __name__ == "__main__":
    main()
