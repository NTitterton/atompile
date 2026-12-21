"""Export single-copy starting poses and two independently supported final states."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import bevel_flex_results as results
import bevel_relax as experiment
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from nanollm.bevel import geometry, relaxed

CARD = Path("cards/bevel-flex.md")
DEST = Path("artifacts/experiments/bevel-flex")
RECEIPT = Path("reports/bevel-flex-dataset.json")
SOURCES = tuple(
    map(
        Path,
        (
            "sources/catalog.json",
            "sources/objects.csv",
            "third_party/Diamond_Machine_Parts.LICENSE",
            "configs/bevel.json",
            "configs/bevel-flex.json",
            "reports/bevel-checks.json",
            "reports/bevel-testing.json.gz",
            "reports/bevel-cold.json.gz",
            "reports/bevel-selection.json",
            "reports/bevel-peaks.json",
            "reports/bevel-flex-runs.json.gz",
            "reports/bevel-flex.json",
        ),
    )
)


def provenance(path):
    name = "bevel-flex-plan.json" if path == experiment.peaks.CONFIG else path.name
    return "provenance/" + name


def batched(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def record(row, frames, i, arrays):
    j = row["job"]
    rigid = relaxed.ident(j["peak"], j["index"], "rigid")
    history = arrays.get("history", np.empty((0, 2)))
    after = relaxed.ident(j["peak"], j["index"], j["mode"]) if len(history) else None
    return dict(
        job=i,
        peak=j["peak"],
        from_state=rigid,
        to_state=after,
        **results.row_fields(row, frames),
        energy_ev=history[:, 0].tolist(),
        force_norm_ev_a=history[:, 1].tolist(),
    )


def contacts(entries):
    # A rejected starting pose lacks the numerical results of minimization.
    keys = list(dict.fromkeys(k for r in entries for k in r))
    values = [{k: r.get(k) for k in keys} for r in entries]
    sheet = pa.Table.from_pylist(values)
    if any(pa.types.is_null(t.type) for t in sheet.schema) or sheet.to_pylist() != values:
        raise ValueError("Expected a complete contact list with at least one relaxation")
    return sheet


def states(pair, frames):
    if len(pair) != 2 or tuple(item[0]["job"]["mode"] for item in pair) != relaxed.SUPPORTS:
        raise ValueError("Expected two support conditions")
    first = None
    for row, arrays in pair:
        frame = frames[row["job"]["peak"]]
        raw = relaxed.state(frame, row, arrays, settled=False)
        if first is None:
            first = {k: v for k, v in raw.items() if not isinstance(v, np.ndarray)}
            yield raw
        elif first != {k: v for k, v in raw.items() if not isinstance(v, np.ndarray)}:
            raise ValueError("Different starting arrays, forces or energies for a matched pair")
        if "solver" in row:
            yield relaxed.state(frame, row, arrays, settled=True)


def read_job(root, book, i):
    data, arrays = experiment.load_pair(root / f"{i:04d}.json", book["context"])
    if book["records"][i] != dict(row=data["row"], array_hash=data["array_hash"]):
        raise ValueError("Changed raw position file")
    return data["row"], arrays


def store(pkg, name, table, part=0):
    file = pkg.path.parent / f"{name}-{part:04d}.parquet"
    pq.write_table(
        table,
        file,
        compression="zstd",
        row_group_size=9 if name == "states" else 2048,
        use_dictionary=False,
    )
    if not pq.ParquetFile(file).read().equals(table):
        raise ValueError("Array data did not round trip")
    pkg.table(name, "test", file, rows=len(table))
    file.unlink()


def tables(pkg, frames, book, root):
    sites, edges = relaxed.reference()
    store(pkg, "sites", sites)
    store(pkg, "bonds", edges)
    outcomes = []
    seen = set()
    vectors = 0
    count = 0
    for part, indices in enumerate(batched(range(len(book["records"])), 72)):
        chunk = []
        for ids in batched(indices, 2):
            pair = [read_job(root, book, i) for i in ids]
            for i, (r, arrays) in zip(ids, pair, strict=True):
                outcomes.append(record(r, frames, i, arrays))
            for state in states(pair, frames):
                key = state["state_id"]
                if key in seen:
                    raise ValueError("Repeated identifier")
                seen.add(key)
                if state["forces_ev_a"] is not None:
                    vectors += relaxed.N
                count += state["support"] == "rigid"
                chunk.append(state)
        store(pkg, "states", pa.Table.from_pylist(chunk, schema=relaxed.STATE), part)
        print(part, len(seen), "states", flush=True)
    store(pkg, "contacts", contacts(outcomes))
    return dict(starts=count, force_vectors=vectors, settled=len(seen) - count)


def build(dest):
    cfg, base, frames = experiment.inputs()
    book = experiment.archive(cfg, frames)
    root = experiment.RUNS / book["context"]
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new directory")
    if experiment.read(results.DEST)["archive"] != digest(experiment.REPORT):
        raise ValueError("Unmatched conclusions")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        pkg = Package(Path(tmp) / "snapshot")
        info = tables(pkg, frames, book, root)
        if info["starts"] != 387:
            raise ValueError("Incomplete peak coverage")
        for path in SOURCES:
            pkg.add(path, provenance(path))
        pkg.finish(
            CARD,
            "AtomPile Bevel Flex",
            "contacts",
            dict(SOURCE=geometry.RAW, VECTORS=f"{info['force_vectors']:,}"),
        )
        result = verify(pkg.path, sha256=digest(pkg.path / "manifest.json"))
        result.update(
            counts=dict(pkg.totals),
            **info,
            archive=digest(experiment.REPORT),
            command=digest(Path(__file__)),
            reader=digest(Path(relaxed.__file__)),
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Choose a new directory")
        pkg.path.rename(dest)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DEST)
    p.add_argument("--out", type=Path, default=RECEIPT)
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        p.error("Choose a new receipt")
    obj = build(a.dest)
    atomic_json(a.out, obj)
    print(a.out, obj["sha256"], obj["counts"], obj["force_vectors"])
