"""Convert a complete physical repair lineage into six-token supervision."""

from __future__ import annotations

from pathlib import Path

from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league, program


def units():
    cfg = game.settings()["training"]
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            yield seed, arm


def split(seed):
    seeds = game.settings()["training"]["seeds"]
    if seed not in seeds:
        raise ValueError("Unexpected replay seed")
    return "validation" if seed == seeds[-1] else "train"


def convert(data, lane, seed, arm):
    if (seed, arm) not in units():
        raise ValueError("Unknown training group")
    z = program.example(data, lane, seed)
    key = f"{seed}.{arm}.{data['round']:03}.{lane}"
    # Scores are recomputed on each host, including the unshaped credit.
    # Retain full precision in the original trajectories.
    for field in ("scores", "mean_credit"):
        z[field] = [round(x, 11) for x in z[field]]
    return dict(id=key, split=split(seed), arm=arm, **z)


def examples(root: Path, seed: int, arm: str, *, limit=None):
    if (seed, arm) not in units():
        raise ValueError("Unexpected trajectory")
    if limit is not None and not 1 <= limit < game.settings()["training"]["rounds"]:
        raise ValueError("Incorrect short rehearsal")
    # Verify recorded updates, geometry changes, promotions and trajectory identity.
    report = league.start(root, seed, arm, None, None, verify=True, portable=True, limit=limit)
    _, folder = league.locations(root, seed, arm)
    trials = []
    for step in range(limit or game.settings()["training"]["rounds"]):
        data = league.restore(folder / f"round-{step:03}.json.gz")["round"]
        trials.extend(convert(data, j, seed, arm) for j in range(len(game.openings())))
    if len({r["id"] for r in trials}) != len(trials):
        raise ValueError("Repeated decision")
    return dict(
        seed=seed,
        arm=arm,
        split=split(seed),
        rows=len(trials),
        chain=report["chain"] if report is not None else None,
        sha256=fingerprint(trials),
    ), trials
