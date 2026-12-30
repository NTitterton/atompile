"""Freeze constant-mass patterns using only the public Whole Pattern training sample."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from atompile import fixed_rim as search
from atompile import pattern_tables as tables
from atompile import tooth_combinations as combos
from atompile.fetch import digest

from . import pattern_sweeps as sweep

g, c, a = search.g, search.c, sweep.a
ARCHIVE = "f00924115e71042aed150114bd7463eac547cb6d6ebd72e83fdf2299b4cbedaf"
RULES = Path("configs/fixed-rim.json")
SPEC = "0af61580ad8d56f4b62939a6a90e5c1aea1e9a94b8a6e9257000e4687c3ffb36"
LEDGER = Path("reports/pattern-inputs.json")
TRAINING = "7090e12a26cca2ef09bec6ae3c4a0e888b1999feb360f80321c8961b15b615ad"
PICKS = Path("reports/fixed-rim-designs.json")
PROOF = Path("reports/fixed-rim-proof.json.gz")
CAP = 4_000_000
TEAMS = ("fixed", *(str(j) for j in g.REGISTERS))


def settings():
    cfg = sweep.verify_file(RULES, SPEC)
    original = sweep.verify_file(LEDGER, sweep.LEDGER)
    new = tuple(tuple(row) for row in cfg["offsets_mA"])
    exclude = {*g.OFFSETS["train"], *g.OFFSETS["test"], *combos.OFFSETS}
    loads = g.levels(cfg["load_first"], cfg["magnitudes"])
    old = {*c.torques("train"), *c.torques("test"), *g.levels(combos.FIRST, combos.BANDS + 3)}
    if (
        cfg["archive"] != ARCHIVE
        or cfg["mass_mDa"] != original["mass_mDa"]
        or cfg["periods"] != list(search.PERIODS)
        or cfg["registers"] != list(g.REGISTERS)
        or cfg["phases_64"] != [1, 3]
        or cfg["angles"] != 2 * c.ANGLES
        or len(set(new)) != len(new)
        or len(new) != 8
        or set(new) & exclude
        or any((3 * x) ** 2 + y**2 > 300**2 for x, y in new)
        or any((-x, -y) not in new for x, y in new)
        or set(loads) & old
        or len(set(loads)) != 36
    ):
        raise ValueError("Different assembly or overlapping test conditions")
    return cfg


def source():
    return {
        **a.modules(search, c, g, tables, combos, sweep),
        __name__: digest(Path(__file__)),
    }


def sites(key):
    if key not in TEAMS:
        raise ValueError("Unknown registration")
    return [
        site
        for site in range(g.SIZE["train"])
        if key == "fixed" or str(g.placement("train", site)[2]) == key
    ]


def inventory(db):
    doc = sweep.verify_file(sweep.f.REPORTS["train"], TRAINING)
    all_sites = []
    for i in sites("fixed"):
        physical = tables.panel(db, "train", i)
        tables.verify(i, physical, doc["rows"][i])
        all_sites.append(c.windows(physical.sums()))
    blocked = tables.exclusions(db)
    if blocked != g.balance(sweep.verify_file(LEDGER, sweep.LEDGER)["drift_ids"]):
        raise ValueError("Changed center limit")
    return np.stack(all_sites), blocked


def design(lines, blocked, key, reverse):
    cases = sites(key)
    local = lines[cases].reshape(-1, 16, 256)
    results = {}
    maximum = search.CAP + 1
    for p in search.PERIODS:
        item = search.minimax(local, blocked, p, reverse=reverse)
        if item["cost"] > maximum:
            raise ValueError("Expanded class excluded a previous design")
        maximum = item["cost"]
        site, k = divmod(item["path"][-1]["worst"], len(c.torques("train")))
        results[str(p)] = dict(**item, site=cases[site], torque=c.torques("train")[k])
        print("checked", key, p, "number of active settings", len(item["path"]), flush=True)
    return results


def verify_steps(item, values, p, blocked):
    """Check each real tester move, the reduced objective, and the outer gap."""
    steps = item["path"]
    active = []
    next_index = int(search.costs(values, search.FLAT[0]).argmax())
    for step in steps:
        word = step["word"]
        if (
            step["added"] != next_index
            or next_index in active
            or g.read(word) in blocked
            or p % search.period(word)
        ):
            raise ValueError("Unexpected challenger or drawing")
        active.append(next_index)
        row = search.costs(values, word)
        next_index = int(row.argmax())
        if (
            step["lower"] != int(row[active].max())
            or step["upper"] != int(row.max())
            or next_index != step["worst"]
            or step["lower"] > item["cost"]
            or step["upper"] < item["cost"]
        ):
            raise ValueError("Inconsistent active load or bound")
    if (
        not steps
        or steps[-1]["lower"] != steps[-1]["upper"]
        or item["word"] != steps[-1]["word"]
        or search.period(item["word"]) != item["period"]
    ):
        raise ValueError("Incomplete proof")


def reread(db, solutions, lines, blocked):
    """Recover all chosen losses from the 256 signed samples per training placement."""
    assignments = {i: set() for i in sites("fixed")}
    for key, plots in solutions.items():
        if set(plots) != {str(p) for p in search.PERIODS}:
            raise ValueError("Missing repeat length")
        points = sites(key)
        for idx, item in plots.items():
            verify_steps(item, lines[points].reshape(-1, 16, 256), int(idx), blocked)
            for i in points:
                assignments[i].add(item["word"])
    checked = []
    for i, words in assignments.items():
        panel = tables.panel(db, "train", i)
        compared = {}
        for word in sorted(words):
            actual = c.square(panel.at(word)).sum(0)
            if not np.array_equal(actual, search.costs(lines[i], word)):
                raise ValueError("Training angular cost mismatch")
            compared[word] = actual.tolist()
        checked.append(compared)
    for key, plots in solutions.items():
        for item in plots.values():
            witness = max(t for i in sites(key) for t in checked[i][item["word"]])
            t = c.torques("train").index(item["torque"])
            if item["cost"] != witness or witness != checked[item["site"]][item["word"]][t]:
                raise ValueError("Different witness")
    return checked


def store(data, verify):
    raw = a.WRITE(data)
    if len(raw) > CAP or PROOF.is_symlink():
        raise ValueError("Unexpected proof size or path")
    if not verify and not PROOF.exists():
        with PROOF.open("xb") as stream:
            stream.write(gzip.compress(raw, mtime=0))
    with gzip.open(PROOF, "rb") as stream:
        reconstructed = stream.read(CAP + 1)
    if reconstructed != raw or json.loads(reconstructed) != data:
        raise ValueError("Different training proof")
    return digest(PROOF)


def build(root, verify):
    cfg = settings()
    db = tables.evidence(root, sha256=ARCHIVE)
    lines, blocked = inventory(db)
    solutions = {k: design(lines, blocked, k, verify) for k in TEAMS}
    measured = reread(db, solutions, lines, blocked)
    proof = store(dict(solutions=solutions, measured=measured), verify)
    doc = dict(
        settings=SPEC,
        source=source(),
        archive=ARCHIVE,
        training=TRAINING,
        inputs=sweep.LEDGER,
        mass_mDa=cfg["mass_mDa"],
        conditions=len(lines) * len(c.torques("train")),
        grids=len(lines),
        signed_checks=sum(len(row) for row in measured) * 38,
        proof=proof,
        designs={
            k: {
                p: {label: v for label, v in value.items() if label != "path"}
                for p, value in plots.items()
            }
            for k, plots in solutions.items()
        },
    )
    sweep.record(PICKS, doc, verify)
    return doc


def locked(pin):
    cfg = settings()
    doc = sweep.verify_file(PICKS, pin)
    if (
        doc["settings"] != SPEC
        or doc["source"] != source()
        or doc["mass_mDa"] != cfg["mass_mDa"]
        or doc["proof"] != digest(PROOF)
        or doc["archive"] != ARCHIVE
        or doc["training"] != TRAINING
        or doc["inputs"] != sweep.LEDGER
        or set(doc["designs"]) != set(TEAMS)
        or doc["conditions"] != 2432
        or doc["grids"] != 64
    ):
        raise ValueError("Unrecognized deployment study")
    for plots in doc["designs"].values():
        if set(plots) != {str(p) for p in search.PERIODS}:
            raise ValueError("Incomplete comparison")
        for p, v in plots.items():
            if search.period(v["word"]) != v["period"] or int(p) % v["period"]:
                raise ValueError("Changed repeat length")
    return doc
