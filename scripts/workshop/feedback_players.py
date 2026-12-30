"""Cross each set of trained weights with each prompt and commit the trials."""

import argparse
from pathlib import Path

from nanollm.workshop import feedback_players as m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--play", choices=m.moves.VIEWS)
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    for name in ("fit", "tokens"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for field in ("plain", "informed", "checkpoints", "repeat", "labels"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    a = parser.parse_args()
    if a.output.is_symlink():
        parser.error("Use a real output directory")
    if a.play:
        if not (a.plain and a.informed and a.checkpoints) or a.repeat or a.labels:
            parser.error("Provide --plain, --informed and --checkpoints for inference")
        m.predict(
            dict(plain=a.plain, informed=a.informed),
            a.output / a.play,
            a.checkpoints,
            a.fit,
            a.tokens,
            a.play,
            reserve=a.reserve_gb,
            guard=a.guard_service,
        )
    else:
        if not a.repeat or not a.labels or a.plain or a.informed or a.checkpoints:
            parser.error("Provide --repeat and --labels for the two runs")
        m.r.cache.budget(m.PICKS.parent, a.reserve_gb, 4_000_000)
        m.record([a.output, a.repeat], a.fit, a.tokens, a.labels, verify=a.verify)


if __name__ == "__main__":
    main()
