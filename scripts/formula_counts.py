"""Look up one or more reduced formulas in verified AtomPile composition counts."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import formulas

from atompile.lookup import reduced

ROOT = Path(__file__).resolve().parents[1]
HEADER = ("query", "split", "formulas", *formulas.FIELDS)


def find(path, pin, values, all_ratios=False):
    """Report zero matches explicitly, with audit entries on separate lines."""
    keys = {}
    for x in dict.fromkeys(values):
        key = reduced(x)
        name = formulas.display(key)
        if all_ratios:
            name = name.translate(formulas.DIGITS)
        keys[x] = name.encode("ascii")
    wanted = set(keys.values())
    matches = defaultdict(lambda: [0] * (len(formulas.FIELDS) + 1))
    sha = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        header = stream.readline()
        if header != ("split,formula," + ",".join(formulas.FIELDS) + "\n").encode("ascii"):
            raise ValueError("Changed counts header")
        sha.update(header)
        for line in stream:
            sha.update(line)
            split, name, rest = line.split(b",", 2)
            if all_ratios:
                name = name.translate(None, b"0123456789")
            if name in wanted:
                row = matches[name, split.decode("ascii")]
                row[0] += 1
                for i, count in enumerate(rest.split(b","), 1):
                    row[i] += int(count)
    if sha.hexdigest() != pin:
        raise ValueError("The table does not match the verified formula report")
    return [
        dict(zip(HEADER, [query, part, *matches[name, part]], strict=True))
        for query, name in keys.items()
        for part in formulas.PARTS
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("formula", nargs="+")
    p.add_argument(
        "--all-ratios", action="store_true", help="Match exactly these elements in all ratios"
    )
    p.add_argument("--table", type=Path, default=ROOT / "artifacts/formulas" / formulas.FILENAME)
    a = p.parse_args()
    pin = json.loads((ROOT / "reports/formulas.json").read_text())["csv_sha256"]
    data = find(a.table, pin, a.formula, a.all_ratios)
    writer = csv.DictWriter(sys.stdout, fieldnames=HEADER, lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
