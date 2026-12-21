"""Retain complete decisions and their motion evidence for a five-way nominal screen."""

from __future__ import annotations

import gzip
import hashlib
import json
import tempfile
from itertools import chain, zip_longest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import transfer
from nanollm.revision import filter_report as analysis
from nanollm.revision import nominal
from nanollm.revision.questions import read, store_json

from . import cycles
from .fetch import atomic_json, digest
from .integrated import same

DEST = Path("artifacts/atompile/cycle-filter")
META = ("plan.json", "locked.json", "report.json", "motions.jsonl.gz")
CHOICES = pa.schema(
    dict(
        id=pa.string(),
        slot=pa.int16(),
        mesh=pa.string(),
        pitch_ps=pa.float64(),
        load_pn_nm=pa.float64(),
        policy=pa.string(),
        actions=pa.list_(pa.string()),
        short_utility=pa.list_(pa.float64()),
        nominal=pa.list_(pa.bool_()),
        nominal_passes=pa.int16(),
        hidden_passes=pa.list_(pa.int16()),
        hidden_delivery=pa.list_(pa.float64()),
        **dict.fromkeys(analysis.ARMS, pa.string()),
        **{arm + "_delivery": pa.float64() for arm in analysis.ARMS},
        **{arm + "_passes": pa.int16() for arm in analysis.ARMS},
    )
)
TABLES = {
    "decisions.parquet": ("cycle_filter_choices", CHOICES),
    "motion.parquet": ("cycle_filter_trials", cycles.SCHEMA),
}


def fingerprint(item):
    """Recover the exact hashes written by atomic_json, including numeric types."""
    data = json.dumps(item, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return hashlib.sha256(data.encode()).hexdigest()


def measured_phase(lines, phase, proof):
    identity = fingerprint(phase)
    result = {}
    recorded = hashlib.sha256()
    for i, req in enumerate(phase["requests"]):
        for code in sorted({p["move"] for p in req["selected"].values()}):
            line = next(lines, None)
            if not line:
                raise ValueError("Missing cycle measurement")
            idx, action, cases = json.loads(line)
            if (idx, action) != (i, code):
                raise ValueError("Wrong placement or record order")
            row = dict(
                recipe=identity, id=req["id"], action=code, build=proof["build"], cases=cases
            )
            recorded.update(fingerprint(row).encode("ascii"))
            result[i, code] = transfer.session(phase["config"], req, code, existing=cases)
    if (
        proof["recipe"] != identity
        or recorded.hexdigest() != proof["motions"]
        or len(result) != proof["distinct"]
        or sum(map(len, result.values())) != proof["trials"]
        or sum(r["steps"] for group in result.values() for r in group.values()) != proof["steps"]
    ):
        raise ValueError("Motion evidence disagrees with receipt")
    return result


def tables(plan, lock, warm, stress):
    return {
        "decisions.parquet": analysis.decisions(plan, lock, warm, stress),
        "motion.parquet": chain(
            cycles.rows(nominal.phase(plan), warm), cycles.rows(nominal.phase(plan, lock), stress)
        ),
    }


def check(folder=DEST, parent=nominal.PARENT):
    files = read(folder / "manifest.json")
    if set(files) != set(META) | set(TABLES) or any(
        digest(folder / key) != val for key, val in files.items()
    ):
        raise ValueError("Different cycle filter outputs")
    plan, lock, report = [read(folder / name) for name in META[:3]]
    if (
        plan != nominal.prepare(parent)
        or report["screen"]["build"] != report["challenge"]["build"]
        or report["screen"] != lock["screen"]
    ):
        raise ValueError("Changed filter inputs or simulator")
    with gzip.open(folder / META[3], "rt", encoding="utf-8") as stream:
        warm = measured_phase(stream, nominal.phase(plan), report["screen"])
        if lock != nominal.lock_choices(plan, report["screen"], warm):
            raise ValueError("Different actions after nominal turns")
        stress = measured_phase(stream, nominal.phase(plan, lock), report["challenge"])
        if next(stream, None) is not None:
            raise ValueError("Unexpected extra records")
    for key, expected in tables(plan, lock, warm, stress).items():
        table = pq.ParquetFile(folder / key).read()
        if not table.schema.equals(TABLES[key][1]) or any(
            a != b for a, b in zip_longest(table.to_pylist(), expected)
        ):
            raise ValueError(f"Wrong cycle data in {key}")
    if not same(report, analysis.summarize(plan, lock, warm, stress, report["challenge"])):
        raise ValueError("Changed stress comparison")
    return files


def build(dest, plan, lock, warm, stress, report):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        for key, obj in zip(META[:3], (plan, lock, report), strict=True):
            atomic_json(folder / key, obj)
        with gzip.GzipFile(folder / META[3], "wb", mtime=0, compresslevel=5) as stream:
            for phase in (warm, stress):
                for (i, code), cases in sorted(phase.items()):
                    row = json.dumps([i, code, cases], allow_nan=False) + "\n"
                    stream.write(row.encode())
        for key, expected in tables(plan, lock, warm, stress).items():
            table = pa.Table.from_pylist(list(expected), schema=TABLES[key][1])
            pq.write_table(table, folder / key, compression="zstd")
        atomic_json(folder / "manifest.json", {p.name: digest(p) for p in sorted(folder.iterdir())})
        check(folder)
        folder.rename(dest)


def finish(plan, lock, warm, stress, proof, *, verify=False, export=False):
    result = analysis.summarize(plan, lock, warm, stress, proof)
    if not verify:
        if export:
            raise ValueError("Verify before export")
        store_json(nominal.REPORT, result)
    else:
        if read(nominal.REPORT) != result:
            raise ValueError("Changed filter report")
        if export:
            if DEST.exists():
                if check()["report.json"] != digest(nominal.REPORT):
                    raise ValueError("Conflicting export")
            else:
                build(DEST, plan, lock, warm, stress, result)
    return result


def add_release(pkg, folder, parent):
    if not parent or pkg.files.get("provenance/revision/manifest.json", {}).get("sha256") != digest(
        parent / "manifest.json"
    ):
        raise ValueError("Include the original revision study")
    files = check(folder, parent)
    for key in ("manifest.json", *META):
        pkg.add(folder / key, "provenance/cycle-filter/" + key, sha256=files.get(key))
    for key, (name, _) in TABLES.items():
        pkg.table(name, "test", folder / key, sha256=files[key])
