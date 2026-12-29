"""Record blind edit decisions, or verify their digests and scores on CPU."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import ranking_players as u


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--fit", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--original", type=Path, default=u.original.FOLDER)
    p.add_argument("--checkpoints", type=Path, default=u.backbone.CHECKPOINTS)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--guard-service", action="store_true")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--record", action="store_true")
    a = p.parse_args()
    training = u.sealed(a.fit)
    obs = u.enc.observations("test", u.r.MENUS)
    args = a.root, a.original, a.checkpoints, a.fit, obs, training
    if a.record:
        u.predict(*args, guard=a.guard_service, reserve=a.reserve_gb)
    report, data = u.proposals(*args)
    u.write(report, data, a.verify)
    print("proposed", len(obs), u.digest(u.k.DECISIONS))


if __name__ == "__main__":
    main()
