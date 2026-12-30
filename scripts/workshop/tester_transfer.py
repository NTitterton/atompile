"""Fit two training-only responses and compare with a frozen learned tester."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile import tester_transfer as t
from atompile.fetch import digest

if __package__:
    from . import load_incentives as old
else:
    import load_incentives as old

db, m = old.tables, old.m
SEEDS = old.api.g.game.SEEDS
TRAIN = "b35fedf2720c0022c5ada7db4532de9ca08454e14e7e6579ce2b87b7ec402ff4"
TEST = "2ab450662b06f1de2bc91c50248317be5afd47a106a9d39f98bbbeb6c69a63c0"
DATA = "dfbf3ee803d5877a99fb80ab169506805acd38afb6fe905f25eac7dac89faac5"
FIT = Path("reports/tester-transfer-fit.json")
RESULT = Path("reports/tester-transfer.json")


def check(keys, observed):
    if not np.array_equal(keys, observed):
        raise ValueError("Different known incumbent costs")


def train(args):
    games = db.prior.evidence(args.data, sha256=old.TRAIN)
    records = list(db.prior.rounds(games, "train"))
    raw = old.api.game(records)
    if len(records) != 1024:
        raise ValueError("Incomplete training set")
    report = old.read(old.ROOT / "load-incentives-training.json", TRAIN)["results"]
    out = {}
    for view, (path, pin) in old.FITS.items():
        run = old.read(path, pin)["run"]
        root = getattr(args, view)
        base = old.signed(root, None, run["base"])["base"]
        seeds = {}
        for i in map(str, SEEDS):
            y = old.signed(root, i, run["seeds"][i]["files"]["scores.safetensors"])
            b, learned = t.payoffs(raw, base, y["league"], y["tester"], report[view][i])
            model = t.fit(b, raw[-1])
            actions, fallback = t.choose(model, raw[-1])
            one = t.objectives(b, actions["single"])[1]["objective"]
            table = t.objectives(b, actions["table"])[1]["objective"]
            test = t.objectives(b, learned)[1]["objective"]
            if (
                fallback
                or table > one + 1.0e-7
                or abs(report[view][i]["mixed"]["constant"]["objective"] - one) > 1e-7
                or abs(report[view][i]["mixed"]["learned"]["objective"] - test) > 1e-7
            ):
                raise ValueError("Wrong training objective")
            seeds[i] = dict(model=model, train=dict(single=one, table=table, learned=test))
        out[view] = seeds
    return dict(training=TRAIN, data=old.TRAIN, players=out)


def deploy(games, blocked, players):
    """Inputs only. Do not open the test trial or decision tables here."""
    probes = []
    chosen = []
    for i, row in enumerate(db.rows(games, "games", "test")):
        p = db.unpack("test", i, row, blocked)
        probes.append(p)
        # Recompute from measurements rather than from the trial answers.
        guess, _ = db.g.guess(p, blocked)
        start = db.api.incumbent(p, guess)
        chosen.append(int(guess[start].argmax()))
    k = t.keys(np.array(chosen, dtype=np.int64))
    if len(k) != 960 or set(players) != set(old.FITS):
        raise ValueError("Need every test observation and designer")
    actions = {}
    for view in players:
        if set(players[view]) != set(map(str, SEEDS)):
            raise ValueError("Incomplete training runs")
        for seed, item in players[view].items():
            if item["model"]["rows"] != 1024:
                raise ValueError("Need all training examples")
            actions[view, seed] = t.choose(item["model"], k)
    return probes, k, actions


def evaluate(args):
    fitted = old.read(FIT, args.fit)
    if (
        fitted["tools"] != tools()
        or fitted["training"] != TRAIN
        or fitted["data"] != old.TRAIN
        or fitted["version"] != "tester-transfer-fit-1"
    ):
        raise ValueError("Different controls")
    games = db.evidence(args.data, sha256=DATA)
    blocked = db.prior.source.w.exclusions(games)
    probes, k, actions = deploy(games, blocked, fitted["players"])
    old_scores = old.read(old.ROOT / "load-incentives-test.json", TEST)["results"]
    library = db.prior.library(list(db.rounds(games, "train", blocked)), blocked)
    picks, _, z = db.decisions(games, probes, blocked, library)
    if (
        picks
        != old.read(old.PICKS, "804dc7fd63b5fb7907e07611ea16589b71350b54ccef23fc2cff6a61c77eff0b")[
            "picks"
        ]
    ):
        raise ValueError("Different original decisions")
    actual = old.api.game(list(db.rounds(games, "test", blocked)))
    check(k, actual[-1])
    group = np.array([x.site // 8 % 4 for x in db.api.REQUESTS])
    out = {}
    for view in old.FITS:
        y = z[view]
        results = {}
        for seed in SEEDS:
            i = str(seed)
            a, b = (m.key(view, view, m.a.label(seed, name)) for name in ("league", "tester"))
            ref = old_scores[view + "/" + view][i]
            bonuses, learned = t.payoffs(actual, y["base"], y[a], y[b], ref)
            choice, fallback = actions[view, i]
            results[i] = dict(fallback=fallback, **t.measure(bonuses, choice, learned, ref, group))
        out[view] = results
    return dict(
        fit=args.fit,
        data=DATA,
        reference=TEST,
        rows=len(k),
        counts=np.bincount(k, minlength=8).tolist(),
        scores=out,
    )


def tools():
    return dict(
        control=digest(Path(t.__file__)),
        scoring=digest(Path(t.game.__file__)),
        archive=digest(Path(old.__file__)),
        script=digest(Path(__file__)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("fit", "test"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--plain", type=Path)
    p.add_argument("--informed", type=Path)
    p.add_argument("--fit")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    early = args.phase == "fit"
    if (
        early
        and (not args.plain or not args.informed or args.fit)
        or not early
        and (args.plain or args.informed or not args.fit)
    ):
        p.error("Give training scores for fit and only a fitted model digest for test")
    dest = FIT if early else RESULT
    if dest.is_symlink() or dest.exists() != args.verify:
        p.error("Use a fresh file to record")
    results = train(args) if early else old.rounded(evaluate(args))
    report = dict(version="tester-transfer-" + args.phase + "-1", tools=tools(), **results)
    data = (json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()
    if len(data) > 250000:
        raise ValueError("Oversized comparison")
    if args.record:
        with dest.open("xb") as f:
            f.write(data)
    if dest.read_bytes() != data:
        raise ValueError("Different comparison")
    print(dest, digest(dest))


if __name__ == "__main__":
    main()
