"""Rebuild Move 42 and its 207 balanced interiors from one indexed follower."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import all_cuts as sweep
from . import tooth_recipe as parts

rule = sweep.rule
PIN = "e9f9dc7a9fef77d57752fdcdde0f8eff26e9349f4fa138a2b504d941a5cf122d"
REFERENCE = "211b30f74c990ecaeb6a47c961b22bbf40f8d80e40a893c986c9d84e7bb3d910"
PLAN = Path("reports/cut-recipe.json")
BYTES = 24_178
ROTOR_COUNT = 2_090_413


def parse(raw):
    if type(raw) is not bytes or len(raw) != BYTES or hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Different balanced cut recipe")
    return json.loads(raw)


def load(path=PLAN):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != BYTES:
        raise ValueError("Check the cut recipe file")
    with path.open("rb") as f:
        return parse(f.read(BYTES + 1))


@dataclass(frozen=True)
class Library:
    """All carbon indices are into the mask 963 stock, before any interior cuts."""

    driver: parts.Structure
    stock: parts.Structure
    base: tuple[int, ...]
    chains: tuple[tuple[int, ...], ...]
    parent: str
    references: dict[str, str]

    def selection(self, name):
        """Return the named balance class and indices into the path list."""
        if name == rule.START:
            return "parent", ()
        if type(name) is not str or name not in self.references:
            raise ValueError("Expected Move 42 or a registered balanced drawing")
        group, *tail = name.split("-")
        paths = tuple(int(t) for t in tail)
        if name != sweep.name(group, paths):
            raise ValueError("Use the original cut identifier")
        return group, paths

    def removed(self, name):
        group, paths = self.selection(name)
        extra = [i for k in paths for i in self.chains[k]]
        sites = sorted([*self.base, *extra])
        expected = 0 if not paths else rule.GROUPS[group][1]
        if len(extra) != expected or len(set(sites)) != len(sites):
            raise ValueError("Repeated or missing carbon")
        return sites

    def follower(self, name):
        group, _ = self.selection(name)
        expected = self.parent if group == "parent" else self.references[name]
        mass = rule.MASS if group == "parent" else rule.GROUPS[group][-1]
        child, _ = parts.remove(self.stock, np.asarray(self.removed(name), dtype=np.int64))
        if child.signature() != expected or child.mass_mDa + self.driver.mass_mDa != mass:
            raise ValueError("Changed drawing, hydrogen caps, bonds or mass")
        return child

    def verify(self):
        self.follower(rule.START)
        count = sum(len(self.follower(name).numbers) for name in self.references)
        if count != ROTOR_COUNT:
            raise ValueError("Different number of atoms across the balanced drawings")
        return dict(drawings=len(self.references), follower_atoms=count)


def library(driver, reference, recipe):
    """Check both solid parts, every index and all registered reference digests."""
    raw = (
        json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    checked = parse(raw)
    motor = parts.Structure.read(driver)
    stock = parts.Structure.read(reference)
    refs = checked["references"]
    if (
        checked["version"] != "cut-recipe-1"
        or motor.signature() != parts.S8
        or checked["driver"] != parts.S8
        or stock.signature() != REFERENCE
        or checked["stock"] != REFERENCE
        or checked["cap_A"] != parts.LENGTH
        or len(checked["chains"]) != rule.COUNT
        or len(checked["base"]) != 1171
        or checked["atoms"] != ROTOR_COUNT
        or Counter(k.split("-")[0] for k in refs) != sweep.COUNTS
        or len(set(refs.values())) != sum(sweep.COUNTS.values())
    ):
        raise ValueError("Wrong stock parts or cut set")
    out = Library(
        motor,
        stock,
        tuple(checked["base"]),
        tuple(tuple(v) for v in checked["chains"]),
        checked["parent"],
        refs,
    )
    for ids in (out.base, *out.chains):
        if len(set(ids)) != len(ids) or any(
            type(j) is not int or not 0 <= j < len(stock.numbers) or stock.numbers[j] != 6
            for j in ids
        ):
            raise ValueError("Invalid carbon positions")
    out.follower(rule.START)
    return out


def from_tables(db, recipe=None):
    """Accept an authenticated Gear Bodies or Balanced Cuts rotor split."""
    stock = {}
    for batch in db.batches("rotors", "geometry"):
        for row in batch.to_pylist():
            k = row.get("id", row.get("gear"))
            if k in ("S8", "reference"):
                if k in stock:
                    raise ValueError("Duplicate rotor")
                stock[k] = row
    if set(stock) != {"S8", "reference"}:
        raise ValueError("Need the driver and solid mask 963 follower")
    return library(stock["S8"], stock["reference"], load() if recipe is None else recipe)
