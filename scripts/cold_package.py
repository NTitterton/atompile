"""Package two interlocking, opposite-direction cold start studies."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import bevel_package as parquet
import drive_handoff as freeze
import pyarrow as pa
import two_way_results as pairs

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from nanollm.transmission import cold

R = Path("reports")
CARD = Path("cards/cold-starts.md")
PLAN = {
    "development": {0.01: "train"},
    "validation": {0.005: "validation"},
    "test": {0.005: "test", 0.0025: "repeat"},
    "duration": {0.005: "duration", 0.0025: "duration_repeat"},
}
FILES = {
    "catalog.json": Path("sources/catalog.json"),
    "objects.csv": Path("sources/objects.csv"),
    "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    "tooth-static.json": R / "tooth-static.json",
    "starting-speed.json": Path("configs/starting-speed.json"),
}
for key, report in freeze.STUDIES.items():
    FILES[key + ".json"] = report.study.PLAN
    FILES[key + "-choice.json"] = R / (key + "-choice.json")
    FILES[key + "-outcomes.json"] = R / report.REPORT


def encode(name, stage, rows):
    """Yield one matched setup and two raw records. Preserve each original row order."""
    for position, (a, b) in enumerate(pairs.study.paired(rows)):
        t = a["trial"]
        setup = (t["start"], float(t["dx"]), float(t["dz"]), float(t["scale"]))
        keys = cold.keys(name, a["policy"], a["index"], setup, t["pitches"], t["dt"])
        values = pairs.pair(a, b)
        x, y = (pairs.base.drive.value(r["run"]) for r in (a, b))
        joined = dict(
            **keys,
            forward=x,
            reverse=y,
            forward_pass=a["run"]["admissible"],
            reverse_pass=b["run"]["admissible"],
            floor=values["floor"],
            utility=values["training"],
        )
        launches = []
        for k, (item, credit) in enumerate(((a, x), (b, y))):
            m = item["run"]
            case = item["trial"]
            if (
                (case["start"], case["dx"], case["dz"], case["scale"]) != setup
                or t["dt"] != m["dt_ps"]
                or t["pitches"] != m["pitches"]
                or not 0 <= credit <= 1.01
                or item["atoms"] != 198230
            ):
                raise ValueError("Different installation, credit or resolution")
            launches.append(
                dict(
                    **keys,
                    order=2 * position + k,
                    load_pn_nm=m["request"]["loads"][0],
                    status=m["status"],
                    passed=m["admissible"],
                    failures=m["failures"],
                    credit=credit,
                    steps=m["steps"],
                    initial_angle_rad=item.get("initial_angle_rad"),
                    **{s: m.get(s) for s in cold.METRICS},
                    action_sha256=m.get("action_sha256"),
                    peak_at_output_pitch=item.get("trace", {}).get("follower_pitch"),
                    record_json=json.dumps(item, allow_nan=False, separators=(",", ":")),
                )
            )
        yield PLAN[stage][t["dt"]], joined, launches


def tables(studies):
    prepared = defaultdict(list)
    seen = {}
    for name, book in studies.items():
        for stage in PLAN:
            if stage not in book:
                continue
            for split, row, launches in encode(name, stage, book[stage]["rows"]):
                sig = row["pair_id"]
                evidence = (
                    row["forward"],
                    row["reverse"],
                    tuple((r["passed"], r["action_sha256"], r["failures"]) for r in launches),
                )
                if seen.setdefault(sig, evidence) != evidence:
                    raise ValueError("Conflicting repeated reference")
                prepared["pairs", split].append(row)
                prepared["starts", split].extend(launches)
    return {
        k: pa.Table.from_pylist(v, schema=cold.PAIRS if k[0] == "pairs" else cold.STARTS)
        for k, v in prepared.items()
    }


def metadata(book):
    return {k: {a: v for a, v in data.items() if a != "rows"} for k, data in book.items()}


def export(pkg):
    books = {}
    for name, report in freeze.STUDIES.items():
        report.build(report.study.RUNS, R, R, "duration", True, False)
        with gzip.open(R / report.ARCHIVE) as f:
            books[name] = json.load(f)
    for (config, split), t in tables(books).items():
        parquet.add(pkg, config, split, t)
    for key, p in FILES.items():
        pkg.add(p, "provenance/" + key)
    raw = pkg.path.parent / "sources.json"
    atomic_json(raw, {k: metadata(v) for k, v in books.items()})
    pkg.add(raw, "provenance/sources.json")
    pkg.finish(
        CARD, "AtomPile Cold Starts", "pairs", dict(PARENT=pairs.study.settings()["snapshot"])
    )
    sha = digest(pkg.path / "manifest.json")
    return dict(
        **verify(pkg.path, sha256=sha),
        counts=dict(pkg.totals),
        sources=digest(raw),
        command=digest(Path(__file__)),
        reader=digest(Path(cold.__file__)),
    )


def build(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new dataset path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Package(Path(tmp) / "dataset", link_large=False)
        report = export(pkg)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Destination changed")
        pkg.path.rename(dest)
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("artifacts/experiments/cold-starts"))
    p.add_argument("--out", type=Path, default=R / "cold-starts-dataset.json")
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError("Choose a new receipt path")
    record = build(a.dest)
    atomic_json(a.out, record)
    print(record)
