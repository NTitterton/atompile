"""Make standalone lookups by chemical formula from the checked CSV without embedding frames."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import formulas

from atompile.fetch import digest
from atompile.records import SYMBOLS

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(__file__).with_suffix(".html")
PROGRAM = "<!-- FORMULA_ROWS -->"
SPLITS = tuple(n.encode("ascii") for n in formulas.PARTS)
SHARDS = 64
CORE = frozenset((b"H", b"B", b"C", b"N", b"Si", b"Ge"))
NUMBERS = re.compile(rb"[0-9]+")
SYMBOL = re.compile(rb"[A-Z][a-z]?")


def shard(name):
    """Stable range partition. A query only needs to inflate one block."""
    n = 0
    for byte in name:
        n = (31 * n + byte) % SHARDS
    return n


def groups(table, pin, full):
    h = hashlib.sha256()
    bank = {}
    counts = Counter()
    with gzip.open(table, "rb") as f:
        header = f.readline()
        if header != ("split,formula," + ",".join(formulas.FIELDS) + "\n").encode("ascii"):
            raise ValueError("Wrong formula header")
        h.update(header)
        for r in f:
            h.update(r)
            s, name, counts_csv = r.split(b",", 2)
            atoms = SYMBOL.findall(name)
            counts[s] += 1
            if not (full or len(atoms) <= 2 or CORE.issuperset(atoms)):
                continue
            ratios = NUMBERS.findall(name)
            if not atoms or len(atoms) != len(ratios):
                raise ValueError("Missing reduced counts")
            key = b".".join(atoms)
            if key not in bank:
                bank[key] = bytearray()
            bank[key].extend(
                bytes([48 + SPLITS.index(s)]) + b"," + b".".join(ratios) + b"," + counts_csv
            )
    if h.hexdigest() != pin["csv_sha256"] or counts != Counter(
        {k: pin["splits"][k.decode("ascii")]["formulas"]["frames"]["groups"] for k in SPLITS}
    ):
        raise ValueError("Input does not match the pinned v1 composition counts")
    return bank


def blocks(bank):
    buckets = [bytearray(b"\n") for _ in range(SHARDS)]
    n = 0
    for key in sorted(bank):
        part = buckets[shard(key)]
        part.extend(b"#" + key + b"\n")
        part.extend(bank[key])
        n += bank[key].count(10)
    return buckets, n


def compress(b):
    out = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=out, compresslevel=6, mtime=0) as f:
        f.write(b)
    return base64.b64encode(out.getvalue()).decode("ascii")


def render(template, source, bank, full):
    if template.count(PROGRAM) != 1:
        raise ValueError("Missing data slot")
    buckets, n = blocks(bank)
    meta = dict(
        version="formulas-v1",
        sha256=source["csv_sha256"],
        symbols=SYMBOLS[1:],
        splits=list(formulas.PARTS),
        fields=list(formulas.FIELDS),
        full=full,
        core=sorted(x.decode("ascii") for x in CORE),
        systems=len(bank),
        entries=n,
        lengths=list(map(len, buckets)),
    )
    payload = [
        '<script type="application/json" id="metadata">'
        + json.dumps(meta, ensure_ascii=True)
        + "</script>"
    ]
    for i, chunk in enumerate(buckets):
        payload.append(f'<script type="text/plain" id="shard-{i}">' + compress(chunk) + "</script>")
    return template.replace(PROGRAM, "\n".join(payload))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", type=Path, default=ROOT / "artifacts/formulas" / formulas.FILENAME)
    p.add_argument("--full", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    out = a.out or ROOT / (
        "artifacts/formulas/index.html" if a.full else "examples/data/formulas.html"
    )
    if out.suffix != ".html" or out.resolve() == TEMPLATE.resolve():
        p.error("Choose an HTML destination separate from the template")
    source = json.loads((ROOT / "reports/formulas.json").read_bytes())
    bank = groups(a.table, source, a.full)
    page = render(TEMPLATE.read_text(), source, bank, a.full)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(page)
    print(len(bank), "element sets", out.stat().st_size, "bytes", digest(out))


if __name__ == "__main__":
    main()
