"""Bind the 207 balanced cuts to the original generator without opening test outcomes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from atompile import all_cuts as sweep
from atompile import tooth_recipe
from atompile.fetch import digest
from nanollm.workshop import four_cuts as generator

rule = generator.rule
ROOT = Path("reports")
OUT = ROOT / "cut-recipe.json"
PINS = {
    "four-cuts-list": "868fd94e286ace94004283196531c07b7baaca5e5d4b70a340da84c4cda3595f",
    "trim-exchange": "e38387a55dc30857dc37c1edd7a01cd469f2289c80e181134f2c0b1f9e1a9f91",
    "all-cuts-ranks": "7fcbc2d3bfda79000a6e20131112d291591b395b5712df09d58a0cc12f5f27b4",
    "four-cuts": "467247d0fab2779095a635b64e25e5b7790c8af34e4163d93c2cd47a2e5cb918",
}


def source(key):
    path = ROOT / (key + ".json")
    if path.is_symlink() or digest(path) != PINS[key]:
        raise ValueError("Different geometry inputs")
    return json.loads(path.read_bytes())


def build():
    driver, body = generator.p.c.stock()
    parent = source("trim-exchange")["drawings"][rule.START]
    first = source("four-cuts")["drawings"]
    panel = source("four-cuts-list")
    features = panel["features"]
    ranks = source("all-cuts-ranks")
    jobs = ranks["jobs"]
    sign = generator.f.signature
    if (
        sign(driver) != tooth_recipe.S8
        or sign(body.build(parent["removed"]).part) != parent["follower"]
        or rule.edge.stamp(parent["removed"]) != features["carbon_sha256"]
        or ranks["plan"] != PINS["four-cuts-list"]
        or len(first) != 11
        or set(first) != {k for k, v in jobs.items() if v["nominated"]}
        or Counter(v["group"] for v in jobs.values()) != sweep.COUNTS
    ):
        raise ValueError("Wrong parent or list of drawings")

    references = {}
    atoms = 0
    for name, job in sorted(jobs.items()):
        group, paths = job["group"], job["paths"]
        if sweep.name(group, paths) != name:
            raise ValueError("Changed cut identifier")
        ids = rule.sites(parent, features["chains"], paths)
        child = body.build(ids).part
        references[name] = sign(child)
        atoms += len(child.atoms.numbers)
        if (
            rule.edge.stamp(ids) != job["carbon_sha256"]
            or name in first
            and references[name] != first[name]["follower"]
            or generator.p.c.mass(driver.atoms) + generator.p.c.mass(child.atoms)
            != rule.GROUPS[group][-1]
        ):
            raise ValueError("Different carbon placement, mass or atom order")
    if len(set(references.values())) != 207:
        raise ValueError("Duplicate drawing")
    return dict(
        version="cut-recipe-1",
        sources=PINS,
        cap_A=tooth_recipe.LENGTH,
        driver=sign(driver),
        stock=sign(body.base),
        parent=parent["follower"],
        base=parent["removed"],
        chains=[v[1] for v in features["chains"]],
        references=references,
        atoms=atoms,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify"))
    args = parser.parse_args()
    doc = build()
    raw = (json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if OUT.is_symlink() or len(raw) > 48_000:
        raise ValueError("Invalid file or unexpected size")
    if args.mode == "record":
        with OUT.open("xb") as stream:
            stream.write(raw)
    elif OUT.read_bytes() != raw:
        raise ValueError("Stored cut recipe no longer matches the drawings")
    print(digest(OUT), len(raw), len(doc["references"]), doc["atoms"])


if __name__ == "__main__":
    main()
