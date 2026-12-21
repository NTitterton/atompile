"""Join verified source readings back to the compressed-frame site order."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import close_origins as origin

from atompile.fetch import digest
from atompile.snapshot import Snapshot

OUT = "close-distances.csv.gz"


def collect(archive, folder, cache):
    info = json.loads((folder / "close-origins.json").read_bytes())
    source = Snapshot(archive, sha256=info["parent"])
    objects = {
        r["lock_id"]: r["sha256"]
        for b in source.batches("inventory", "catalog")
        for r in b.to_pylist()
    }
    table = folder / origin.PAIR_TABLE
    if digest(table) != info["pair_table"]:
        raise ValueError("Changed close-pair table")
    script = digest(Path(origin.__file__))
    pending = {}
    visited = set()
    with gzip.open(table, "rt", newline="") as f:
        for row in csv.DictReader(f):
            token = row["lock_id"]
            checksum = objects[token]
            if token not in visited:
                receipt = json.loads((cache / (token + ".json")).read_bytes())
                if receipt["settings"] != dict(
                    token=token, sample=info["pair_table"], sha256=checksum, script=script
                ):
                    raise ValueError("Different source receipt")
                visited.add(token)
                for p in receipt["pairs"]:
                    k = token, p["source_row"], p["i"], p["j"], tuple(p["shift"])
                    if k in pending:
                        raise ValueError("Repeated physical pair")
                    pending[k] = p
            key = (
                token,
                int(row["source_row"]),
                int(row["i"]),
                int(row["j"]),
                tuple(int(row["shift_" + s]) for s in "xyz"),
            )
            p = pending.pop(key)
            if p["geometry"] != row["geometry_sha256"] or p["published"] != float(row["angstrom"]):
                raise ValueError("Changed geometry or sites")
            yield dict(
                **row,
                upstream_angstrom=p["upstream"],
                upstream_max_force_ev_a=p["peak"],
                object_sha256=checksum,
            )
    if pending or len(visited) != info["objects"]:
        raise ValueError("Missing source or pair")


def write(path, rows):
    buf = io.StringIO()
    encoder = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    encoder.writeheader()
    encoder.writerows(rows)
    data = buf.getvalue().encode()
    if path.exists():
        if gzip.decompress(path.read_bytes()) != data:
            raise ValueError("Different site export")
        return
    with path.open("xb") as f, gzip.GzipFile(fileobj=f, filename="", mtime=0, mode="wb") as gz:
        gz.write(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--cache", type=Path, default=Path("runs/close-origins"))
    a = p.parse_args()
    rows = list(collect(a.snapshot, a.reports, a.cache))
    write(a.reports / OUT, rows)
    print(len(rows), digest(a.reports / OUT))
