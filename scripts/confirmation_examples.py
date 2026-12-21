"""Export the two-by-three mount and tooth comparison at the portable starting tooth."""

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears import confirmation, exchange, mount_game, panel, tandem, tournament

NAMES = (
    "mix1",
    "prior_cuts_new_mount",
    "candidate_intact",
    "new_cuts_prior_mount",
    "trim_league",
    "prior_intact",
)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/confirmation.json"))
    p.add_argument("--base", type=Path, default=Path("runs/tooth"))
    p.add_argument("--prior", type=Path, default=Path("runs/mount-game"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/examples/crossover"))
    p.add_argument("--designs", nargs="+", choices=NAMES, default=NAMES)
    a = p.parse_args()
    cfg = mount_game.read(a.config)
    study = confirmation.protocol(a.base, a.prior, cfg)
    arena = tournament.Arena(study["cfg"])
    for name in a.designs:
        program = study["choices"][name]
        driver, follower, span, offset, reg = program
        provenance = dict(
            study=cfg["version"],
            policy=name,
            program=program,
            lock=study["prior_game_lock"],
            plan=digest(a.config),
        )
        out = a.dest / name
        if out.exists():
            if panel.open_pair(out)[0]["source"] != provenance:
                raise ValueError("Different program or earlier design")
        else:
            exchange.package(
                out,
                arena.a[driver],
                arena.b[follower],
                tandem.Mount(span, offset, reg),
                arena.brief,
                provenance=provenance,
                **cfg["protocol"]["confirm"],
            )
        result = panel.open_pair(out)[0]
        print(name, result["composition"]["atoms"], result["simulation"]["status"], flush=True)
