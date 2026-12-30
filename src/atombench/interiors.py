"""AtomBench Interiors. Independent standard-library reader for the bounded gear study."""

from __future__ import annotations

import gzip
import math

from atompile.practice import parse

from . import files, transfer

NAME = "interiors"
ANSWERS = transfer.ANSWERS
WIDTH = 20
PACKET = "a2c2530b8720a7cea06ae2883f94d3de162373507830ae801c320cce257c7d1e"
N = 96
FAMILIES = ("spiral", "vault", "fork")
GRIDS = ("original", "shifted")
TARGET = 2000
FAILED = -1_000_001
PLAN = "07f16e06f2e30ffacf20df61e6e5e914eaffe4078131636c19918975f4983580"
HEAD = """Strengthen a hydrocarbon gear by moving carbon from one opening to another.
Select one equal-mass exchange to maximize the smallest fractional stiffness gain across eight rim sectors. A pass requires at least 0.2% gain in each.
Each row gives a move number, carbon count, then cut and fill locations.
Locations give angle (degrees), radius and height (tenths of an angstrom), and estimated whole-rim loss for a cut or gain for a fill. Each estimate is a rounded 32*log2(1+ppm) bin capped at 999. These estimates use the starting gear.
move count  cut(deg r z loss)  fill(deg r z gain)"""


def descriptor(chain):
    sign, sites, angle, radius, height, ppm = chain
    if (
        sign not in (-1, 1)
        or not 2 <= len(sites) <= 10
        or type(ppm) is not int
        or not 0 <= ppm < 2**50
    ):
        raise ValueError("Invalid chain")
    return (
        len(sites),
        5 * (round(angle / 5) % 72),
        radius,
        height,
        min(999, round(32 * math.log2(1 + ppm))),
    )


def prompt(row):
    if len(row["pairs"]) != WIDTH:
        raise ValueError("Expected twenty options")
    lines = [HEAD]
    for i, (cut, fill) in enumerate(row["pairs"]):
        a, b = row["chains"][cut], row["chains"][fill]
        left, right = descriptor(a), descriptor(b)
        if left[0] != right[0] or a[0] != -1 or b[0] != 1:
            raise ValueError("Unbalanced exchange")
        lines.append(" ".join(map(str, (i, *left, *right[1:]))))
    lines.append('Reply once with a JSON object containing "move", an integer from 0 to 19.')
    return "\n".join(lines)


def inventory(info, raw):
    """Take exactly the chosen drawings. The rejected parents leave holes in the IDs."""
    if info["version"] != "bounded-chains-3" or info["panel"] != [96, 2611, 2508, 1920]:
        raise ValueError("Unexpected study")
    expanded = gzip.decompress(raw)
    geometry = parse(expanded)
    if files.digest(expanded) != info["geometry"] or geometry["rules"] != info["rules"]:
        raise ValueError("Changed menu")
    rows = []
    for family in FAMILIES:
        names = info["families"][family]["chosen"]
        eligible = [
            entry["row"]
            for entry in geometry["pools"]
            if entry["parent"]["family"] == family and entry["row"]
        ]
        chosen = eligible[:32]
        if len(chosen) != 32 or [r["id"] for r in chosen] != names:
            raise ValueError("Wrong drawing order")
        rows.extend(chosen)
    if len({q["id"] for q in rows}) != N or files.digest(files.encode(rows)) != info["menus"]:
        raise ValueError("Different decisions offered")
    return rows


def prepare(info, raw):
    return [{"id": r["id"], "prompt": prompt(r)} for r in inventory(info, raw)]


def normalize(response, q):
    return transfer.normalize(response, q, WIDTH)


def reward(ppm):
    if ppm is None or ppm == FAILED:
        return -1.0
    return ppm / (TARGET + abs(ppm))


def evaluate(rows, weakest, moves):
    """The proposal stays fixed when the loads shift by half a sector."""
    if len(rows) != len(moves) or not rows or set(weakest) != set(GRIDS):
        raise ValueError("Need the same choices and two complete grids")
    if any(m is not None and (type(m) is not int or not 0 <= m < WIDTH) for m in moves):
        raise ValueError("One legal move or a missing choice per wheel")
    scores = {}
    for grid, matrix in weakest.items():
        if len(matrix) != len(rows) or any(
            len(g) != WIDTH or any(type(x) is not int or not FAILED <= x < 2**50 for x in g)
            for g in matrix
        ):
            raise ValueError("Expected integer gains in ppm for all moves")
        result = {}
        for group in ("all", *FAMILIES):
            indices = [
                i for i, q in enumerate(rows) if group == "all" or q["id"].startswith(group + ".")
            ]
            if not indices:
                continue
            picked = [None if moves[i] is None else matrix[i][moves[i]] for i in indices]
            n = len(picked)
            passes = sum(v is not None and v >= TARGET for v in picked)
            result[group] = dict(
                wheels=n,
                valid=sum(x is not None for x in picked),
                passes=passes,
                pass_rate=passes / n,
                positive=sum(v is not None and v > 0 for v in picked),
                unresolved=picked.count(FAILED),
                feasible=sum(max(matrix[i]) >= TARGET for i in indices),
                reward=math.fsum(reward(x) for x in picked) / n,
            )
        scores[grid] = result
    return scores
