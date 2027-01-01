"""Build an offline selector for the original inputs of the published v1 dataset.

Use an authenticated inventory for a new build. The self-contained page can
also be checked against the source lock and published file hashes offline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from atompile import selection
from atompile.catalog import Catalog
from atompile.fetch import digest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "examples/data/inputs.html"
REPORT = ROOT / "reports/input-guide.json"
TEMPLATE = Path(__file__).with_suffix(".html")
OPEN = b'<script type="application/json" id="inventory">'
CLOSE = b"</script>"
PLACEHOLDER = b"__AUDITED_INPUTS__"
PINS = {
    "reports/atompile.json": "f3b7bdc5aab5003196b898d0975c79b0d8d5639a3eae1ea46da2e81eb1a9ca8c",
    "reports/science-sources.csv": "0f3ecf8f347589a5b3440f0993a5067a46a9c2f000c47965ae432a753d0b47f9",
    "sources/v1.json": "00c7e6b5471fa30b63036d7441c6c470f5d90f53448cf6328c3265dc4c88feaf",
    "sources/catalog.json": "550bdf225c37d4f915aa712ee4604507de2c8948a4659457973e0a46db0e61ea",
    "sources/objects.csv": "efacc67cb16d6a1207a309f9b6163c3ac752a48b54ca6cfff5a56a57f2830968",
}
# Bind file-level counts and digests even without a copy of the v1 inventory.
PAYLOAD = "000c2fac4b719835f22898f4c288cd7873d6bf465ef41347785f18caa8ea0269"
MAX_PAGE = 2_500_000
TOTAL = 2_268_438_651_571
N = 2404
DETAILS = (
    "examined",
    "sampled_out",
    "invalid_geometry",
    "frames",
    "atoms",
    "frame_bytes",
    "signal_bytes",
)
PRESETS = {
    "demo": ("carbon-gap", "graphene-adatoms", "graphene-qmc", "jarvis-layers"),
    "carbon": ("carbon",),
    "partial": ("mp-phonons", "qm9-density"),
    "machine": ("moore",),
    "all": (),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return (
        json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def lock():
    for name, expected in PINS.items():
        path = ROOT / name
        if path.is_symlink() or digest(path) != expected:
            raise ValueError("Changed source " + name)
    catalog = Catalog.load(ROOT / "sources")
    chosen = selection.read(catalog, ROOT / "sources/v1.json")
    report = json.loads((ROOT / "reports/atompile.json").read_bytes())
    with (ROOT / "reports/science-sources.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    credits = {row["source"]: row for row in rows}
    if len(credits) != len(rows) or set(credits) != set(chosen.sources) or len(credits) != 61:
        raise ValueError("Changed source coverage")
    return catalog, chosen, report, credits


def read_inventory(path, report):
    import pyarrow.parquet as pq

    from atompile.audit import OBJECTS

    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size > 800_000
        or digest(path) != report["inventory_sha256"]
    ):
        raise ValueError("Supply the pinned v1 inventory file")
    with pq.ParquetFile(path) as f:
        if not f.schema_arrow.equals(OBJECTS) or f.metadata.num_rows != 2585:
            raise ValueError("Wrong audit table")
        return f.read(use_threads=False).to_pylist()


def assemble(rows):
    catalog, chosen, report, credits = lock()
    expected = json.loads((ROOT / "sources/v1.json").read_bytes())
    records = {row["lock_id"]: row for row in rows}
    if (
        len(rows) != len(records)
        or len(records) != len(catalog.shards)
        or selection.from_inventory(catalog, rows, report["totals"]) != expected
    ):
        raise ValueError("Different source inventory")
    entries = []
    for shard in catalog.shards:
        r = records.get(shard.token)
        if (
            r is None
            or (r["source"], r["object"], r["bytes"], r["checksum"], r["url"]) != shard.row()
        ):
            raise ValueError("Different catalog entry")
        if r["status"] == "missing":
            entries.append([shard.key, shard.token])
            continue
        entries.append(
            [
                shard.key,
                shard.token,
                shard.size,
                shard.url,
                shard.checksum,
                r["sha256"],
                *(r[k] or 0 for k in DETAILS),
            ]
        )
    sources = []
    for name, s in sorted(chosen.sources.items()):
        c = credits[name]
        if (
            s.license != c["license"]
            or s.version != c["revision"]
            or s.origin != c["origin"]
            or s.role != c["role"]
            or s.family != c["family"]
        ):
            raise ValueError("Different source attribution")
        sources.append(
            dict(
                id=name,
                origin=s.origin,
                version=s.version,
                credit=c["credit"],
                license=s.license,
                family=s.family,
                role=s.role,
                reader=s.reader,
                fit=int(c["fit_questions"]),
            )
        )
    presets = {
        k: [v.key for v in chosen.select(names)] for k, names in PRESETS.items() if k != "all"
    }
    doc = dict(sources=sources, objects=entries, presets=presets, selection=expected)
    verify(doc, catalog, chosen, report, credits)
    return doc


def verify(doc, catalog, chosen, report, credits):
    """Validate all file identities and compare each source with its published totals."""
    entries = doc["objects"]
    counts = Counter()
    sums = {k: Counter() for k in chosen.sources}
    if doc["selection"] != selection.manifest(catalog, [s.token for s in chosen.shards]):
        raise ValueError("Unexpected release selection")
    for o, v in zip(catalog.shards, entries, strict=True):
        if v[:2] != [o.key, o.token]:
            raise ValueError("Wrong object order or identity")
        if o.key not in chosen.by_key:
            if len(v) != 2:
                raise ValueError("Unverified file offered as an input")
            continue
        if (
            v[2:5] != [o.size, o.url, o.checksum]
            or len(v) != 6 + len(DETAILS)
            or type(v[5]) is not str
            or len(v[5]) != 64
            or any(x not in "0123456789abcdef" for x in v[5])
            or any(type(x) is not int or x < 0 for x in v[6:])
            or (o.checksum.startswith("sha256:") and o.checksum[7:] != v[5])
            or v[6] != sum(v[7:10])
        ):
            raise ValueError("Different byte identity or accounting")
        a = sums[o.source.id]
        a.update(
            full_objects=1,
            verified_bytes=v[2],
            examined=v[6],
            sampled_out=v[7],
            invalid_geometry=v[8],
            frames=v[9],
            atoms=v[10],
            view_bytes=v[11],
            side_bytes=v[12],
        )
        counts[urlsplit(o.url).hostname] += 1
    if (
        len(doc["sources"]) != 61
        or [s["id"] for s in doc["sources"]] != sorted(chosen.sources)
        or sum(counts.values()) != N
        or counts["huggingface.co"] != 2357
        or sum(v["verified_bytes"] for v in sums.values()) != TOTAL
        or set(doc["presets"]) != set(PRESETS) - {"all"}
    ):
        raise ValueError("Different input coverage")
    for key, names in PRESETS.items():
        if key != "all" and doc["presets"][key] != [x.key for x in chosen.select(names)]:
            raise ValueError("Changed preset")
    for metadata in doc["sources"]:
        k = metadata["id"]
        s = chosen.sources[k]
        c = credits[k]
        if (
            metadata
            != dict(
                id=k,
                origin=s.origin,
                version=s.version,
                credit=c["credit"],
                license=s.license,
                family=s.family,
                role=s.role,
                reader=s.reader,
                fit=int(c["fit_questions"]),
            )
            or urlsplit(s.origin).scheme != "https"
            or sums[k]["frames"] != int(c["frames"])
            or sums[k]["verified_bytes"] != int(c["verified_bytes"])
            or any(report["sources"][k].get(j, 0) != n for j, n in sums[k].items())
        ):
            raise ValueError("Different accounting for " + k)
    return sums


def render(doc):
    template = TEMPLATE.read_bytes()
    body = encode(doc).replace(b"<", b"\\u003c")
    if template.count(OPEN + PLACEHOLDER + CLOSE) != 1 or b"</" in body:
        raise ValueError("Unsafe or ambiguous payload")
    if sha(body) != PAYLOAD:
        raise ValueError("Changed file-level payload")
    html = template.replace(PLACEHOLDER, body)
    if len(html) > MAX_PAGE:
        raise ValueError("Unexpected page size")
    return html, dict(
        version="input-guide-1",
        objects=N,
        verified_bytes=TOTAL,
        inputs=PINS,
        inventory_sha256=json.loads((ROOT / "reports/atompile.json").read_bytes())[
            "inventory_sha256"
        ],
        template=digest(TEMPLATE),
        generator=digest(Path(__file__)),
        sha256=sha(html),
        bytes=len(html),
        payload=sha(body),
    )


def payload(html):
    if len(html) > MAX_PAGE or html.count(OPEN) != 1:
        raise ValueError("Unexpected page structure")
    return json.loads(html.split(OPEN, 1)[1].split(CLOSE, 1)[0])


def check(page=PAGE, report=REPORT):
    if any(
        f.is_symlink() or not f.is_file() or f.stat().st_size > limit
        for f, limit in [(page, MAX_PAGE), (report, 8192)]
    ):
        raise ValueError("Expected the guide and its receipt")
    html = page.read_bytes()
    doc = payload(html)
    verify(doc, *lock())
    built, proof = render(doc)
    if html != built or report.read_bytes() != encode(proof):
        raise ValueError("Mismatched page or receipt")
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, help="Original inventory/catalog Parquet file")
    parser.add_argument("--page", type=Path, default=PAGE)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write and (
        args.inventory is None
        or any(f.exists() or f.is_symlink() for f in (args.page, args.report))
        or args.page.resolve() == args.report.resolve()
    ):
        parser.error("Give the source inventory and fresh output paths")
    if args.inventory is not None:
        doc = assemble(read_inventory(args.inventory, lock()[2]))
        page, note = render(doc)
        if args.write:
            for f, raw in ((args.page, page), (args.report, encode(note))):
                with f.open("xb") as out:
                    out.write(raw)
        elif args.page.read_bytes() != page or args.report.read_bytes() != encode(note):
            parser.error("Different v1 report or page")
    result = check(args.page, args.report)
    print(result["sha256"], result["bytes"], result["objects"], result["verified_bytes"])


if __name__ == "__main__":
    main()
