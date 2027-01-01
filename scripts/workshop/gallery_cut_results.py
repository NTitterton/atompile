"""Attach the remaining 196 wheels and their signed tests to the original cutting gallery without changing it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import all_cuts
from atompile.fetch import digest

if __package__:
    from . import gallery_cuts as old
else:
    import gallery_cuts as old

PINS = {
    "site/chains.js": "ec4bd55eb5e6e94fb723f3ed509e02bf5228ab9da5e730641a1f3927563834d9",
    "reports/gallery-cuts.json": "269206d7fded0000280868c9524d3350a649c4ac7b0838322224613fece983ed",
    "scripts/workshop/gallery_cuts.py": "97d7aaaf52d0ad9bdff24253c7b0a2daf7921f9e51f1472bc0ee313fdabc8755",
    "scripts/workshop/gallery.py": "6bd15e6ece715a2da44ef0d22b7edc8be53a882edf8c4857178a282923b7abd5",
    "src/atompile/all_cuts.py": "aeb3c7c6384e85c55cbf3bfa73c1d39563669d3a5d65a9bce714eeaa40080787",
    "reports/all-cuts-ranks.json": "7fcbc2d3bfda79000a6e20131112d291591b395b5712df09d58a0cc12f5f27b4",
    "reports/four-cuts.json": "467247d0fab2779095a635b64e25e5b7790c8af34e4163d93c2cd47a2e5cb918",
    "reports/all-cuts.json": "59e88c6360b86823d1dd6e85469ad1f6e3185f42576174484c4f19f9cdb12a41",
}
PROOF = Path("reports/gallery-cut-results.json")
OUTPUT = Path("site/cut-loads.js")
PREFIX = b"window.nanoCutLoads = "
RANKS = Path("reports/all-cuts-ranks.json")
FORCES = Path("reports/all-cuts.json")
PLAYERS = ("league", "springs", "prior", "base")
COUNT = dict(one=6, two=38, three=80, four=83)


def connect(data, ranks, trials):
    """Associate loads to the exact chain set and the original carbon fingerprint."""
    jobs = ranks["jobs"]
    results = trials["results"]
    prior = data["tests"]
    rows = [r for r in data["candidates"] if "change" in r]
    keys = {all_cuts.name(r["group"], r["paths"]): r for r in rows}
    if (
        len(jobs) != 207
        or len(rows) != 207
        or set(keys) != set(jobs)
        or set(results) != set(jobs)
        or len({r["key"] for r in rows}) != 207
        or set(prior) != set(data["players"])
        or len(prior) != 11
        or trials["reused"] != sorted(prior)
        or trials["new"] != sorted(set(keys) - set(prior))
        or trials["states"] != trials["repeated"]
        or trials["original"] != PINS[str(old.RESULT)]
        or trials["ranks"] != PINS[str(RANKS)]
    ):
        raise ValueError("The earlier and fresh panels must cover the same balanced drawings")
    fresh = {}
    for name, row in keys.items():
        work = jobs[name]
        trial = results[name]
        if (
            work["carbon_sha256"] != row["key"]
            or work["paths"] != row["paths"]
            or work["group"] != row["group"]
            or work["nominated"] != (name in prior)
            or trial["mass_mDa"] != row["mass"]
            or trial["fallback"]
            or trial["nominal_pN_nm"] != 1070
            or row["forecast"] != {s: v["estimate_mdeg"] for s, v in trial["directions"].items()}
        ):
            raise ValueError("Changed gear or spring estimates")
        grade = old.atlas.table(trial)
        for obs in grade["cases"].values():
            if obs["passed"] != (obs["valid"] and obs["returns"] and 20 <= obs["along_mdeg"] <= 40):
                raise ValueError("Inconsistent load credit")
        if name in prior:
            if prior[name] != grade:
                raise ValueError("The earlier record changed")
        else:
            fresh[name] = dict(key=row["key"], test=grade)
    decision = all_cuts.grade(ranks, results)
    if decision != trials["decision"]:
        raise ValueError("Changed search budgets")
    groups = {}
    for group, n in COUNT.items():
        candidates = {k for k, v in keys.items() if v["group"] == group}
        orders = {k: ranks["ranks"][group][k]["order"] for k in PLAYERS}
        if any(len(v) != n or set(v) != candidates for v in orders.values()):
            raise ValueError("Incomplete ordering")
        cohort = decision["groups"][group]
        groups[group] = dict(orders=orders, counts=cohort["histogram"], mass=cohort["mass_mDa"])
    return dict(version=1, sources=PINS, fresh=fresh, groups=groups)


def build():
    for filename, pin in PINS.items():
        path = Path(filename)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed cutting gallery input " + filename)
    base = old.material(old.OUTPUT, old.PREFIX)
    original = json.loads(old.PROOF.read_bytes())
    if original["sha256"] != PINS[str(old.OUTPUT)] or base["sources"] != original["sources"]:
        raise ValueError("Changed gallery receipt")
    trials = json.loads(FORCES.read_bytes())
    payload = connect(base, json.loads(RANKS.read_bytes()), trials)
    script = PREFIX + old.encode(payload).strip() + b";\n"
    if b"<" in script or len(script) > 900_000:
        raise ValueError("Invalid measurement bundle")
    note = dict(
        version=1,
        program=digest(Path(__file__)),
        sources=PINS,
        bytes=len(script),
        sha256=old.prior.movie.sha(script),
        measurements=len(trials["results"]) * 8,
        panels=COUNT,
        fresh=len(payload["fresh"]),
        passes=trials["decision"]["solved"],
        rankings=sum(len(v["orders"]) for v in payload["groups"].values()),
    )
    return script, old.encode(note)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if any(k.is_symlink() or k.exists() != args.verify for k in (OUTPUT, PROOF)):
        p.error("Create both files in fresh locations or verify both")
    script, ticket = build()
    old.prior.movie.once(OUTPUT, script, args.verify)
    old.prior.movie.once(PROOF, ticket, args.verify)
    print(digest(OUTPUT), digest(PROOF), len(script))


if __name__ == "__main__":
    main()
