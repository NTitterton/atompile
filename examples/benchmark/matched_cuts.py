"""Check whether Two Cuts answers fit a particular wheel. Standard library only."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
from itertools import permutations
from pathlib import Path

if __package__:
    from . import two_cuts as game
else:
    import two_cuts as game

ORDERS = tuple(permutations(range(4)))
WRONG = tuple(p for p in ORDERS if all(i != j for i, j in enumerate(p)))
DRAWS = 20_000
SEED = 27010175


def blocks(drafts):
    """Keep the public drawing order within each pair of blank sites."""
    groups = {key: [] for key in game.PAIRS}
    for i, word in enumerate(drafts):
        groups[game.holes(word)].append(i)
    if len(set(drafts)) != 480 or any(len(group) != 4 for group in groups.values()):
        raise ValueError("Expected four distinct test drawings per position pair")
    return list(groups.values())


def offered(table, designs=None):
    """Pay a designer for credit, or an inspector for exposing foregone credit."""
    if designs is not None and (
        len(designs) != len(table) or any(not game.valid(a, False) for a in designs)
    ):
        raise ValueError("Supply a designer answer for each inspected draft")
    rewards = []
    for i, game_row in enumerate(table):
        if len(game_row) != 16 or any(
            len(v) != 16
            or type(n) is not int
            or not 0 <= n <= 128
            or any(type(x) is not int or not 0 <= x <= game.OPENING for x in v)
            or sum(v) > n * game.SCALE
            for v, n in game_row
        ):
            raise ValueError("Invalid physical credit table")
        if designs is None:
            rewards.append([sum(v) for v, _ in game_row])
        else:
            selected = game_row[game.CODES.index(designs[i])][0]
            rewards.append([max(v[j] for v, _ in game_row) - selected[j] for j in range(16)])
    return rewards


def comparisons(actions, rewards, sites, unit):
    """Matrix rows are target gears and columns name the donors of their answers."""
    n = len(actions)
    if (
        unit not in (game.UNIT, game.OPENING, 128)
        or len(rewards) != n
        or not n
        or any(not game.valid(x, True) for x in actions)
        or any(
            len(row) != 16 or any(type(v) is not int or not 0 <= v <= unit for v in row)
            for row in rewards
        )
        or any(len(group) != 4 or any(type(i) is not int for i in group) for group in sites)
        or sorted(i for group in sites for i in group) != list(range(n))
    ):
        raise ValueError("Need ordered scores, complete groups and legal choices")
    own = off = won = lost = ties = moved = better = worse = varied = 0
    raw = []
    for group in sites:
        selected = [actions[i] for i in group]
        rows = [[rewards[i][a] for a in selected] for i in group]
        diagonal = outside = 0
        for i, row in enumerate(rows):
            target = row[i]
            diagonal += target
            for j, v in enumerate(row):
                if i != j:
                    outside += v
                    won += target > v
                    lost += target < v
                    ties += target == v
                    moved += selected[i] != selected[j]
        permutations_sum = sum(sum(rows[i][j] for i, j in enumerate(p)) for p in WRONG)
        if permutations_sum != 3 * outside:
            raise ValueError("Counterfactual totals differ")
        own += diagonal
        off += outside
        better += 3 * diagonal > outside
        worse += 3 * diagonal < outside
        varied += len(set(selected)) > 1
        raw.append([selected, rows])
    numerator = 3 * own - off
    # A count is expressed in robust starts per wheel. Other units are mean credit.
    denom = n if unit == 128 else n * unit
    report = dict(
        original=own,
        alternatives=off,
        own=own / denom,
        other=off / (3 * denom),
        difference=numerator / (3 * denom),
        numerator=numerator,
        denominator=3 * denom,
        wins=won,
        ties=ties,
        losses=lost,
        different=moved,
        varied_pairs=varied,
        higher=better,
        lower=worse,
        equal=len(sites) - better - worse,
    )
    return report, raw


def random_orders():
    """One uniform permutation per site pair. Rejection avoids modulo bias."""
    random_bits = random.Random(SEED).getrandbits
    for _ in range(DRAWS):
        ids = []
        for _ in game.PAIRS:
            k = random_bits(5)
            while k >= 24:
                k = random_bits(5)
            ids.append(k)
        yield bytes(ids)


def shuffled(raw):
    if len(raw) != len(game.PAIRS):
        raise ValueError("The reference distribution uses all 120 site pairs")
    totals = [
        [sum(row[j] for row, j in zip(rows, order, strict=True)) for order in ORDERS]
        for _, rows in raw
    ]
    own = sum(values[0] for values in totals)
    sums = [sum(row[k] for row, k in zip(totals, ids, strict=True)) for ids in random_orders()]
    unit = game.UNIT * 480
    stamp = hashlib.sha256(struct.pack("<" + "q" * len(sums), *sums)).hexdigest()
    ordered = sorted(sums)
    return dict(
        seed=SEED,
        draws=DRAWS,
        sha256=stamp,
        below=sum(v < own for v in sums),
        same=sums.count(own),
        above=sum(v > own for v in sums),
        mean=sum(map(sum, totals)) / (24 * unit),
        interval=[ordered[i] / unit for i in (499, 19499)],
    )


def compare(drafts, table, answers, checks=None):
    """One designer, optionally with an inspector that challenges the same designs."""
    sites = blocks(drafts)
    if len(answers) != len(drafts) or any(not game.valid(v, False) for v in answers):
        raise ValueError("One cut pair required per test drawing")
    actions = [game.CODES.index(v) for v in answers]
    result, raw = comparisons(actions, offered(table), sites, game.UNIT)
    starts, _ = comparisons(actions, [[n for _, n in row] for row in table], sites, 128)
    out = dict(design=result, starts=starts, shuffled=shuffled(raw))
    if checks is not None:
        out["inspection"] = comparisons(checks, offered(table, answers), sites, game.OPENING)[0]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("designer", type=Path, help="480 JSON Lines answers in the public test format")
    p.add_argument(
        "--inspector", type=Path, help="optional 480 opening choices against these designs"
    )
    args = p.parse_args(argv)
    try:
        drafts = game.drawings()["test"]
        actions = game.decode(game.files.response(args.designer), "test")
        checks = (
            None
            if args.inspector is None
            else game.decode(game.files.response(args.inspector), "test", True)
        )
        result = compare(drafts, game.truth("test", drafts), actions, checks)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
