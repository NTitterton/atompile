"""Restore Sectors games and all atom indices using the released tables alone."""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import gear_bodies as gb
from . import guide, sector_results, sectors, tables
from .shim_results import rows
from .snapshot import Snapshot

DIRECTORY = tables.DEFAULT / "sectors"
STAGES = {"train": 996, "test": 440}
STOCK = ("S8", "intact", "reference")
N_DECISIONS = 31
COUNTS = dict(
    rotors=dict(geometry=len(STOCK)),
    games=STAGES,
    measurements={k: n * 7 for k, n in STAGES.items()},
    decisions=dict(test=440 * N_DECISIONS),
)


def evidence(source=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("sectors", {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Expected a trusted Sectors digest")
    db = Snapshot(source, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected Sectors tables")
    return db


def action(value):
    if not isinstance(value, str) or len(value) != 1 or value not in sectors.LETTERS:
        raise ValueError("Expected a letter A to F")
    return sectors.LETTERS.index(value)


def apply(row, letter=None):
    """Deletion set relative to the same H16 stock for the parent and all children."""
    ids = row["body_carbons"]
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or i < 0 or i >= 11274 for i in ids)
        or ids != sorted(set(ids))
        or gb.cuts.stamp(ids) != row["carbon_sha256"]
    ):
        raise ValueError("Invalid parent carbon sites")
    if letter is None:
        return list(ids)
    o = row["options"][action(letter)]
    a, b = o["remove"], o["fill"]
    if (
        not all(
            isinstance(x, list)
            and all(type(i) is int and 0 <= i < 11274 for i in x)
            and x == sorted(set(x))
            for x in (a, b)
        )
        or len(a) != len(b)
        or not 2 <= len(a) <= 10
        or len(a) != o["features"][0]
        or not set(ids).isdisjoint(a)
        or not set(b).issubset(ids)
    ):
        raise ValueError("Invalid exchange paths")
    new = sorted(set(ids).difference(b).union(a))
    if gb.cuts.stamp(new) != o["carbon_sha256"]:
        raise ValueError("Changed edited carbon sites")
    return new


def validate(row, split):
    if split not in STAGES or row["split"] != split:
        raise ValueError("Unexpected Sectors split")
    name = row["id"]
    if split == "train":
        if (
            not re.fullmatch(r"opening\.\d{4}", name)
            or row["branch"]
            not in ("grid", "graph-regular", "graph-varied", "spring-regular", "spring-varied")
            or row["seed"] != (None if row["branch"] == "grid" else 240317)
        ):
            raise ValueError("Expected an opening design")
    elif (
        row["branch"] not in sector_results.BRANCHES
        or row["seed"] not in sector_results.ORIGINS
        or not re.fullmatch(r"(?:fixed|updated)\.\d{6}\.\d{4}", name)
        or not name.startswith(f"{row['branch']}.{row['seed']}.")
    ):
        raise ValueError("Expected a site search")
    observation = sectors.observe(row)
    if sectors.prompt(observation) != row["prompt"] or row["relabelled"] != (
        sectors.prompt(observation, "relabelled") if split == "test" else None
    ):
        raise ValueError("Changed observation")
    bits = sectors.outcomes(row["stiffness_A2"])
    if (
        bits.tolist() != row["passed"]
        or sectors.score(bits).tolist() != row["score"]
        or sum(q["ranked"] for q in row["options"]) != 3
        or len({q["carbon_sha256"] for q in row["options"]}) != 6
    ):
        raise ValueError("Changed outcome or menu")
    for key in sectors.LETTERS:
        apply(row, key)
    return observation, bits


def games(db, split):
    if split not in STAGES:
        raise ValueError("Unknown split")
    seen = set()
    names = set()
    for row in rows(db, "games", split):
        validate(row, split)
        uid = row["id"]
        pin = row["carbon_sha256"]
        if uid in names or pin in seen:
            raise ValueError("Repeated parent")
        seen.add(pin)
        names.add(uid)
        yield row
    if len(names) != STAGES[split]:
        raise ValueError("Missing parent")


def training(source=DIRECTORY, *, sha256=None):
    yield from games(evidence(source, sha256=sha256), "train")


@dataclass
class Stock:
    driver: object
    lattice: object

    @classmethod
    def restore(cls, records):
        seq = list(records)
        if tuple(q["id"] for q in seq) != STOCK:
            raise ValueError("Missing or unexpected stock")
        s8, h16, cut = seq
        if (
            s8["rotor"] != "S8"
            or h16["rotor"] != "H16"
            or cut["rotor"] != "H16"
            or h16["source"] != cut["source"]
            or cut["parent"] != "intact"
            or [r["tooth_mask"] for r in seq] != [0, 0, 963]
        ):
            raise ValueError("Wrong reference")
        parts = []
        for row, src, mask in ((s8, s8, 0), (h16, h16, 0), (cut, h16, 963)):
            variant = gb.tooth_mask(gb.geo.original(src), mask)
            gb.consistent(row, variant)
            parts.append(variant.part)
        return cls(parts[0], gb.cuts.Body(parts[2]))

    @classmethod
    def read(cls, db):
        return cls.restore(rows(db, "rotors", "geometry"))

    def rebuild(self, row, letter=None):
        """Return a checked carbon/hydrogen drawing and cap map in original order."""
        ids = apply(row, letter)
        tag = (row if letter is None else row["options"][action(letter)])["carbon_sha256"]
        cut = gb.convert(self.lattice, ids, tag)
        part = cut.part
        z = part.atoms.numbers
        a, b = part.bonds.T
        counts = [int((z == 6).sum()), int((z == 1).sum()), int(((z[a] == 6) & (z[b] == 6)).sum())]
        if counts != row["counts"] or row["pair_mDa"] != gb.cuts.mass(
            self.driver.atoms
        ) + gb.cuts.mass(part.atoms):
            raise ValueError("Unequal composition")
        return cut


def decision_rows(db):
    """Recover both prompt orders and invert the row-to-action mapping."""
    import collections

    roster = (*sector_results.PLAYERS, *sector_results.RULES)
    out = {"controls": collections.defaultdict(list)}
    for mode in sectors.MODES:
        out[mode] = {
            "logits": collections.defaultdict(list),
            "choices": collections.defaultdict(list),
        }
    iterator = iter(rows(db, "decisions", "test"))
    for menu in games(db, "test"):
        for mode in sectors.MODES:
            for name in roster if mode == "ordered" else sector_results.PLAYERS:
                q = next(iterator, None)
                if q is None or (q["id"], q["mode"], q["player"]) != (menu["id"], mode, name):
                    raise ValueError("Different decision order")
                attack = name.endswith("-tester")
                alphabet = sectors.SECTORS if attack else sectors.LETTERS
                a = sectors.integer(q["action"], 0, len(alphabet) - 1)
                physical = a if attack else sectors.permutation(mode)[a]
                if (
                    q["symbol"] != alphabet[a]
                    or q["physical"] != physical
                    or q["carbon_sha256"]
                    != (None if attack else menu["options"][physical]["carbon_sha256"])
                ):
                    raise ValueError("Changed physical action")
                if name in sector_results.RULES:
                    if q["logits"] is not None:
                        raise ValueError("Unexpected rule logits")
                    out["controls"][name].append(a)
                else:
                    out[mode]["logits"][name].append(q["logits"])
                    out[mode]["choices"][name].append(a)
    if next(iterator, None) is not None:
        raise ValueError("Excess decisions")
    return out


def grade(db):
    items = list(games(db, "test"))
    return sector_results.grade(items, [r["stiffness_A2"] for r in items], decision_rows(db))
