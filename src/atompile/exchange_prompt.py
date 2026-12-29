"""Player-visible fields. The admissibility mask is applied only by the decoder."""

from __future__ import annotations

from . import open_exchange as api

INSTRUCTION = "Strengthen the weakest gear sector. Pair -cut with equal +fill. Read length minus 2, angle in 5 degrees, radius and z+500 in 0.1Å, log loss or gain. Rate A yes B no. Attack sector 0-7."
TESTER = " Weak sector?"


def encode_chain(chain):
    length, angle, r, z, bin_id = api.fields(chain)
    return (
        f" {'+' if chain[0] > 0 else '-'}{length - 2}{angle:02d}{r:03d}{z + 500:03d}{bin_id:03d}?"
    )


def markers(row, view):
    if view not in ("original", "reverse"):
        raise ValueError("Unknown inventory order")
    api.check(row)
    if not row["pairs"]:
        raise ValueError("No legal exchange to score")
    items = [encode_chain(c) for c in row["chains"]]
    if view == "reverse":
        items.reverse()
    return [*items, TESTER]


def prompt(row, view="original"):
    """Return the request and the fixed continuation. Leave the query answers blank."""
    return INSTRUCTION, "".join(markers(row, view))


def collisions(row):
    """Count indistinguishable endpoint descriptions before using position or context."""
    codes = markers(row, "original")[:-1]
    offered = {(codes[a], codes[b]) for a, b in row["pairs"]}
    return len(codes) - len(set(codes)), len(row["pairs"]) - len(offered)
