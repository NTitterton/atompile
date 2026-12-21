"""Collect and export the committed Full Turns submissions without opening the test scores."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.gears import disjoint as dj
from nanollm.gears import turn_arrays as moves
from nanollm.gears import turn_exam as test
from nanollm.gears.tournament import fingerprint

REPORTS = Path("reports")
REPORT = REPORTS / "turn-entries.json"
PANELS = {"test": "all", "disjoint": "seven"}
WIDTHS = {
    "variation-short": 64,
    "coordinates-short": 36,
    "stress-short": 32,
    "field-short": 60,
    "scan": 18,
    "variation-full": 63,
    "coordinates-full": 36,
    "stress-full": 32,
    "field-full": 60,
    "fast": 25,
}
SEEDS = ("617", "1279", "8029")
HEADS = ("short.sft", "short.league", "short.transfer", "full.sft", "full.league", "full.direct")
STYLES = ("adaptive", "fixed")
PROBES = (*range(1, 6), "selected", "short", "league_score")
ROSTER = tuple(
    itertools.product(
        ("geometry", "joint"), ("supervised", "direct", "league"), (*SEEDS, "ensemble")
    )
)


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("Duplicate field in a decision record")
    return d


def check_history(history, pool):
    attempts = history[:5]
    if (
        len(history) < 6
        or len(set(attempts)) != 5
        or not set(attempts) <= set(pool)
        or not set(history[5:]) <= set(attempts)
    ):
        raise ValueError("Expected five distinct legal probes and a tried submission")


class Entries:
    """Keep alternate labels, even if they represent the same full vector of choices."""

    def __init__(self, folder=REPORTS):
        self.folder = folder
        self.files = {}
        self.answers = {}
        self.rows = {"all": test.questions(), "seven": dj.questions()}
        self.ids = {name: [q["id"] for q in rows] for name, rows in self.rows.items()}
        self.hashes = {}
        states = self.read("full-states")
        self.roster = states["roles"]["validation"]["states"]["order"]
        if states["roles"]["test"]["states"]["order"] != fingerprint(self.ids["all"]):
            raise ValueError("Changed test prompt order")

    def read(self, name):
        path = self.folder / (name + ".json")
        self.files[path.name] = digest(path)
        return json.loads(path.read_bytes(), object_pairs_hook=unique)

    def table(self, name, pin, raw=None):
        path = self.folder / (name + "-choices.csv.gz")
        self.files[path.name] = digest(path)
        if self.files[path.name] != pin:
            raise ValueError(f"Changed choice file for {name}")
        data = gzip.decompress(path.read_bytes())
        if raw is not None and hashlib.sha256(data).hexdigest() != raw:
            raise ValueError("Changed uncompressed probe log")
        rows = csv.reader(data.decode("utf-8").splitlines(), strict=True)
        header = next(rows)
        if not all(header) or len(set(header)) != len(header):
            raise ValueError("Repeated or empty field")
        return header, rows

    def add(self, panel, name, ids, values):
        key = f"{panel}/{name}"
        if key in self.answers or self.ids[panel] != ids or len(values) != len(ids):
            raise ValueError("Repeated entry or different questions")
        allowed = (
            (moves.CODES,) * len(ids) if panel == "all" else (q["codes"] for q in self.rows[panel])
        )
        if any(value not in legal for value, legal in zip(values, allowed, strict=True)):
            raise ValueError(f"Illegal move in {key}")
        self.answers[key] = values
        self.hashes[key] = fingerprint(values)

    def check_validation(self, ids):
        if len(ids) != 384 or fingerprint(ids) != self.roster:
            raise ValueError("Different validation questions")

    def wide(self, name):
        meta = {"scan": "scan-fit", "fast": "fast-choices"}.get(name, name)
        receipt = self.read(meta)
        header, items = self.table(name, receipt.get("choices", receipt.get("csv")))
        if header[:2] != ["id", "role"] or len(header) != WIDTHS[name] + 2:
            raise ValueError(f"Missing entries for {name}")
        by = defaultdict(list)
        for line in items:
            if len(line) != len(header) or not set(line[2:]) <= set(moves.CODES):
                raise ValueError("Malformed decision table")
            by[line[1]].append(line)
        required = {"test", "validation"}
        if name.startswith("field-"):
            required.add("disjoint")
        if set(by) != required:
            raise ValueError(f"Wrong question groups for {name}")
        self.check_validation([r[0] for r in by.pop("validation")])
        for role, rows in by.items():
            ids = [r[0] for r in rows]
            for i, label in enumerate(header[2:], 2):
                self.add(PANELS[role], f"{name}/{label}", ids, [r[i] for r in rows])

    def main(self):
        record = self.read("full-choices")
        rows = record["requests"]
        ids = [r["id"] for r in rows]
        members = [f"full.league.{s}" for s in SEEDS]
        expected = max(members, key=lambda name: record["validation_scores"][name]["mean"])
        if (
            record["selected"] != expected
            or record["fits"] != digest(self.folder / "full-fits.json")
            or record["validation"] != digest(self.folder / "full-validation.json")
        ):
            raise ValueError("Changed validation winner or training record")
        names = {"center", "short_delivery", "short_league", "base", "v1", *HEADS}
        names.update(f"{arm}.{seed}" for arm in HEADS for seed in SEEDS)
        if any(set(r["choices"]) != names for r in rows):
            raise ValueError("Missing a full-menu player")
        for key in sorted(names):
            self.add("all", "main/" + key, ids, [r["choices"][key] for r in rows])
        return expected

    def probes(self):
        cfg = self.read("probe-choices")
        header, items = self.table("probe", cfg["sha256"], cfg["raw"])
        cols = [f"{kind}_{k}" for kind in STYLES for k in PROBES]
        if header != ["id", "role", "mode", "stage", "seed", *cols]:
            raise ValueError("Changed search log format")
        records = defaultdict(list)
        for r in items:
            if len(r) != len(header) or r[5] != r[13]:
                raise ValueError("Invalid length or different search openings")
            for pos in (5, 13):
                check_history(r[pos : pos + 8], moves.CODES)
            records[tuple(r[1:5])].append(r)
        req = {(k, *name) for k in ("test", "validation") for name in ROSTER}
        if set(records) != req or sum(map(len, records.values())) != cfg["decisions"]:
            raise ValueError("Missing probe decisions")
        for (role, mode, stage, seed), rows in records.items():
            ids = [r[0] for r in rows]
            if role == "validation":
                self.check_validation(ids)
                continue
            for i, label in enumerate(cols, 5):
                if not label[-1].isdigit():
                    name = f"probes/{mode}.{stage}.{seed}.{label}"
                    self.add("all", name, ids, [r[i] for r in rows])

    def disjoint(self):
        meta = self.read("disjoint-choices")
        plan = Path("configs/disjoint-turns.json")
        spec = json.loads(plan.read_bytes())
        if meta["menu"] != dj.PIN or meta["plan"] != digest(plan) or meta["short_only"]:
            raise ValueError("Different seven-option menu")
        ids = meta["ids"]
        single = spec["single"]
        search = spec["search"]
        kinds = {
            f"{mode}.{s}.{style}"
            for mode in search["inputs"]
            for s in search["stages"]
            for style in STYLES
        }
        if (
            set(meta["single"]) != set(single["primary"] + single["controls"])
            or set(meta["search"]) != kinds
        ):
            raise ValueError("Incomplete disjoint comparison")
        for name, col in meta["single"].items():
            self.add("seven", "main/" + name, ids, col)
        starts = {}
        for name, col in meta["search"].items():
            for history, q in zip(col, self.rows["seven"], strict=True):
                if len(history) != 6:
                    raise ValueError("Wrong search length")
                check_history(history, q["codes"])
            opening = [row[0] for row in col]
            if starts.setdefault(name.rsplit(".", 1)[0], opening) != opening:
                raise ValueError("Different disjoint search openings")
            self.add("seven", "probes/" + name, ids, [row[-1] for row in col])

    def agree(self, full):
        for stage in ("short", "full") if full else ("short",):
            for label, key in self.hashes.items():
                if label.startswith(f"all/field-{stage}/") and label.split("/")[-1].startswith(
                    ("spatial.", "geometry.")
                ):
                    other = label.replace("/field-", "/coordinates-")
                    if self.hashes[other] != key:
                        raise ValueError("Coordinate control disagrees across experiments")
                if (
                    full
                    and label.startswith(f"all/variation-{stage}/raw.delivery.")
                    and not label.endswith(".constant")
                ):
                    other = label.replace(f"variation-{stage}/raw.delivery.", "main/" + stage + ".")
                    if self.hashes[other] != key:
                        raise ValueError("Output head control disagrees across experiments")

    def collect(self, preview=False):
        for name in WIDTHS:
            if not preview or name.endswith("-short") or name == "scan":
                self.wide(name)
        selected = None
        if not preview:
            selected = self.main()
            self.probes()
            self.disjoint()
        self.agree(not preview)
        panels = {}
        for role, ids in self.ids.items():
            votes = [k for k in self.hashes if k.startswith(role + "/")]
            panels[role] = dict(
                requests=len(ids),
                order=fingerprint(ids),
                entries=len(votes),
                distinct=len({self.hashes[k] for k in votes}),
                submissions=len(ids) * len(votes),
                groups=dict(sorted(Counter(k.split("/")[1] for k in votes).items())),
            )
        return dict(
            command=digest(Path(__file__)),
            questions=test.QUESTIONS,
            menu=dj.PIN,
            preview=preview,
            selected=selected,
            panels=panels,
            files=self.files,
            entries=dict(sorted(self.hashes.items())),
        )

    def export(self, key, path):
        panel = key.split("/", 1)[0]
        if key not in self.answers:
            raise ValueError("Use --list for committed entry names")
        raw = (
            json.dumps(dict(zip(self.ids[panel], self.answers[key], strict=True)), indent=2) + "\n"
        )
        parse = dj.parse if panel == "seven" else test.parse
        parse(raw, self.rows[panel])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as out:
            out.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true")
    action.add_argument("--list", action="store_true")
    action.add_argument("--entry")
    parser.add_argument(
        "--preview", action="store_true", help="Read the earlier short and scan studies only"
    )
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if bool(a.entry) != bool(a.out) or (a.preview and a.write):
        parser.error("Pair --entry with --out. Only the complete study can be registered.")
    entries = Entries()
    doc = entries.collect(preview=a.preview)
    if not a.preview:
        if a.write:
            if REPORT.exists() or REPORT.is_symlink():
                raise FileExistsError(REPORT)
            atomic_json(REPORT, doc)
        if json.loads(REPORT.read_bytes(), object_pairs_hook=unique) != doc:
            raise ValueError("Different submission record")
    if a.list:
        print("\n".join(doc["entries"]))
    elif a.entry:
        entries.export(a.entry, a.out)
    else:
        print(doc["selected"], doc["panels"])


if __name__ == "__main__":
    main()
