"""Design two gears together. A candidate specifies two tooth cuts and a mounting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile.fetch import digest

from . import carve, parts, surface, turn_live

CONFIG = Path("configs/joint-design.json")
PIN = "b5db6dbca1c6af944752361a5c81ab1ffcf8fde4d0397a9e8bfd15ea9a897e3e"
MENU = Path("reports/joint-menu.json")
PAIR = "S8-H16"
KEYS = ("S8", "H16")
LIBRARIES = {"suggested": (0, 1, 2, 3, 4, 5, 6, 7), "matched": (0, 8, 9, 10, 11, 12, 13, 14)}
N = 15


def settings():
    if digest(CONFIG) != PIN or digest(turn_live.RECIPES) != turn_live.TESTS:
        raise ValueError("Changed joint design or stress protocol")
    return json.loads(CONFIG.read_bytes())


def integer(seed, *pieces):
    """Order by the bytes of a digest, independently of a system's RNG."""
    message = "\0".join((seed, *(str(s) for s in pieces)))
    return int.from_bytes(hashlib.sha256(message.encode()).digest(), "big")


@lru_cache(maxsize=1)
def parts_bank():
    """Use the bundled, pinned CAD in a temporary database, including on a clean clone."""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        turn_live.setup(folder, PAIR)
        bank = tuple(carve.catalog(parts.cad(k, folder / parts.REFERENCE))[0] for k in KEYS)
    if any(len(b) != 44 or 0 not in b for b in bank):
        raise ValueError("Expected two menus of 44 compatible edits")
    return bank


def checked(cuts):
    if (
        not isinstance(cuts, (tuple, list))
        or len(cuts) != 2
        or any(
            type(c) is not int or c not in menu for c, menu in zip(cuts, parts_bank(), strict=True)
        )
    ):
        raise ValueError("Expected two valid tooth edits")
    return tuple(cuts)


def pair(cuts):
    a, b = checked(cuts)
    first, second = parts_bank()
    return parts.Mesh(first[a].part, second[b].part)


def scan(cuts, clock):
    """The cut changes the coordinates and inertia, never the nominal span grid."""
    if type(clock) is not int or clock not in surface.CLOCKS:
        raise ValueError("Unexpected tooth index")
    bodies = pair(cuts)
    # Grid indexes its span by the original part names.
    installed = parts.Mesh(
        replace(bodies.driver, key=KEYS[0]), replace(bodies.follower, key=KEYS[1])
    )
    return surface.Grid(installed, clock)


def ballots(source):
    """Read two earlier top-eight predictions per request. Never read earlier motion grades."""
    from . import turn_exam

    cfg = settings()["menu"]

    def read(name):
        f = source / (name + ".json")
        if digest(f) != cfg[name]:
            raise ValueError(f"Changed earlier {name}")
        return json.loads(f.read_bytes())

    study = read("study")["arms"]
    ranks = read("policy")["rankings"]
    ids = {r["id"] for r in turn_exam.questions() if r["mesh"] == PAIR and r["position"] <= 3}
    out = []
    if len(ids) != 24 or set(study) != set(ranks) or set(study) != {"screen_75", "self_play"}:
        raise ValueError("Wrong calibration requests")
    for arm in sorted(study):
        for row, top in zip(study[arm], ranks[arm], strict=True):
            if row["id"] in ids:
                out.append(dict(id=row["id"], anchor=arm, mount=row["move"], picks=top))
    if {(a["id"], a["anchor"]) for a in out} != {(i, k) for i in ids for k in study}:
        raise ValueError("Missing prior ranks")
    return out


def choose(votes):
    """Pool the rank points and construct a disjoint control list editing the same sides."""
    cfg = settings()["menu"]
    if len(votes) != cfg["lists"]:
        raise ValueError("Missing prediction list")
    scores = Counter()
    count = Counter()
    for v in votes:
        picks = list(map(checked, v["picks"]))
        if len(set(picks)) != cfg["ranks"] or picks[0] != (0, 0):
            raise ValueError("Invalid or changed edit ranking")
        for c, w in zip(picks, cfg["weights"], strict=True):
            scores[c] += w
            count[c] += 1
    order = sorted(scores, key=lambda c: (-scores[c], c))
    selected = order[: cfg["ranks"]]
    if selected[0] != (0, 0) or any((x == 0) == (y == 0) for x, y in selected[1:]):
        raise ValueError("Side-matched controls require one-sided proposals")
    rng = cfg["matched_seed"]
    for _, b in selected[1:]:
        side = int(b != 0)
        candidates = ((0, c) if side else (c, 0) for c in parts_bank()[side] if c)
        eligible = (c for c in candidates if c not in selected)
        selected.append(min(eligible, key=lambda c: (integer(rng, *c), c)))
    return selected, [dict(cuts=list(k), votes=count[k], points=scores[k]) for k in order]


def book(votes):
    selected, tally = choose(votes)
    if len(selected) != N or len(set(selected)) != N:
        raise ValueError("Missing or repeated program")
    programs = []
    for i, c in enumerate(selected):
        sides = []
        for key, k, bank in zip(KEYS, c, parts_bank(), strict=True):
            v = bank[k]
            sides.append(
                dict(
                    key=key,
                    edit=k,
                    rows=list(v.recipe),
                    sites=len(v.part.atoms),
                    bonds=len(v.part.bonds),
                    deleted=len(v.removed),
                    hydrogens_added=len(v.caps),
                    cad=v.part.origin,
                )
            )
        programs.append(dict(index=i, cuts=list(c), parts=sides))
    return dict(protocol=PIN, programs=programs, tally=tally, votes=votes)


def catalog():
    if digest(MENU) != MENU_PIN:
        raise ValueError("Different joint design menu")
    receipt = json.loads(MENU.read_bytes())
    if receipt != book(receipt["votes"]):
        raise ValueError("Cannot reproduce the edit menu")
    return tuple(tuple(row["cuts"]) for row in receipt["programs"])


def shape(grid):
    spec = settings()["scan"]
    if (
        list(surface.CLOCKS) != spec["clock"]
        or grid.shape != (13, 192, 49, 8)
        or grid.mesh.key != PAIR
        or grid.samples != spec["samples"]
        or len(grid.turn) != spec["samples"] * spec["pitches"]
    ):
        raise ValueError("Wrong contact grid")
    for values, key in (
        (grid.span, "spacing_angstrom"),
        (surface.AXIAL, "axial_angstrom"),
        (surface.DEVIATION, "phase"),
    ):
        a, step, n = spec[key]
        if values.shape != (n,) or not np.allclose(
            values, a + np.arange(n) * step, rtol=0, atol=1e-13
        ):
            raise ValueError("Missing or changed contact stations")
    return (len(grid.span), *grid.shape)


MENU_PIN = "eb6b3279f7e9135aae76bad49b7ad53dd210aeb3e14983b5dc80c2406ee5f587"
