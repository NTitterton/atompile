"""Package revision states, their day-zero placement requests and the long transfer test."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import transfer
from nanollm.revision import outcomes
from nanollm.revision import questions as q
from nanollm.revision.episode import TASK, State
from nanollm.revision.questions import QUESTIONS, ROOT, STEPS, read

from . import cycles
from .curriculum import examples, write
from .fetch import atomic_json, digest

POLICY = pa.schema(
    dict(
        id=pa.string(),
        policy=pa.string(),
        actions=pa.list_(pa.string()),
        move=pa.string(),
        calls=pa.int16(),
        short_utility=pa.float64(),
        short_all_pass=pa.bool_(),
        short_nominal_pass=pa.bool_(),
        first_pass=pa.int16(),
        best=pa.list_(pa.float64()),
        returned=pa.list_(pa.bool_()),
        passed=pa.list_(pa.int16()),
    )
)
META = (
    "fit.json",
    "play.json",
    "test.json",
    "parent.json",
    "locked.json",
    "short.json",
    "long.json",
    "plan.json",
)
INPUTS = {
    "train": "train",
    "validation": "validation",
    **{f"play-{k}": "play" for k in STEPS},
    "recommended": "test",
}


def histories(parents, scored, recommended):
    """Freeze a single policy's trajectory in the test split. Keep other policies separate."""
    for ex, item in zip(parents, scored, strict=True):
        seq = item["results"][recommended]["actions"]
        if item["id"] != ex.id or len(seq) != 5 or len(set(seq)) != 5:
            raise ValueError("Unexpected recommended sequence")
        for k in STEPS:
            yield State(ex, tuple(seq[:k]), True).example()


def comparisons(scored, policies):
    for item in scored:
        if set(item["results"]) != set(policies):
            raise ValueError("Incomplete revision archive")
        for key in policies:
            yield dict(id=item["id"], policy=key, **item["results"][key])


def verify_split(files, parents, role, *, replay=False):
    """Check a complete four-prefix trajectory for every source request."""
    index = {p.id: p for p in parents}
    if len(index) != len(parents):
        raise ValueError("Duplicate parent request")
    seen = {}
    for row in examples(files):
        info = json.loads(row.details)
        p = index[info["parent"]]
        seq = tuple(info["codes"])
        branch = seen.setdefault(p.id, {})
        state = State(p, seq, info["visible"])
        if (
            row.task != TASK
            or row.object != p.object
            or row.split != p.split
            or row.group != p.group
            or row.actions != state.legal
            or json.loads(p.details) != info["brief"]
            or (role in ("validation", "test") and not state.visible)
            or len(seq) in branch
            or replay
            and state.example() != row
        ):
            raise ValueError("Changed revision prefix")
        branch[len(seq)] = (seq, state.visible)
    if set(seen) != set(index):
        raise ValueError("Missing revision observations")
    for path in seen.values():
        if set(path) != set(STEPS) or any(path[k] != (path[4][0][:k], path[4][1]) for k in STEPS):
            raise ValueError("Branched history")


def validate(folder, *, replay=False):
    meta = read(folder / "manifest.json")
    files = meta["files"]
    cfg = q.settings()
    fit = read(folder / "fit.json")
    play = read(folder / "play.json")
    test = read(folder / "test.json")
    parent = read(folder / "parent.json")
    decision = read(folder / "locked.json")
    short = read(folder / "short.json")
    long = read(folder / "long.json")
    plan = read(folder / "plan.json")
    expected = set(META) | {k + ".parquet" for k in (*INPUTS, "test", "policies", "cycles")}
    if (
        set(files) != expected
        or any(digest(folder / k) != v for k, v in files.items())
        or fit["parent"] != files["parent.json"]
        or fit["config"] != digest(q.CONFIG)
        or any(files[item["file"]] != item["sha256"] for item in fit["inputs"].values())
        or any(
            files[f"play-{k}.parquet"] != v["sha256"] or k != v["step"]
            for k, v in zip(STEPS, play["steps"], strict=True)
        )
        or cfg != play["settings"]
        or cfg != short["config"]
        or parent["lineage"]["checkpoint"] != decision["source"]
        or play["origin"] != decision["alternatives"]["supervised"]["sha256"]
        or test["lock"] != files["locked.json"]
        or test["config"] != fit["config"]
        or test["sha256"] != files["test.parquet"]
        or plan["briefs"] != files["test.parquet"]
        or short["selection"] != decision
        or plan["selection"] != decision
        or plan["revision"] != short["source"]
        or plan["test"] != short["scored"]
        or plan["code"] != transfer.source_hashes()
        or plan["config"] != outcomes.cycle_config(cfg)
        or long["recipe"] != files["plan.json"]
    ):
        raise ValueError("Wrong source, study or cycles")
    rows = list(examples([folder / "test.parquet"]))
    if test["rows"] != len(rows) or len(rows) != 576 or len(plan["requests"]) != 72:
        raise ValueError("Unexpected number of test requests")
    tab = pq.ParquetFile(folder / "policies.parquet").read()
    if not tab.schema.equals(POLICY) or tab.num_rows != len(rows) * len(cfg["test"]["policies"]):
        raise ValueError("Different test actions")
    indexed = {r.id: {} for r in rows}
    for record in tab.to_pylist():
        choices = indexed[record.pop("id")]
        policy = record.pop("policy")
        if policy in choices:
            raise ValueError("Duplicate revision decision")
        choices[policy] = record
    proposals = {
        key: [indexed[r.id][key]["actions"] for r in rows] for key in cfg["test"]["policies"]
    }
    summary, decisions = outcomes.summarize(cfg, rows, proposals, decision["recommended"])
    if summary != short["summary"] or any(r["results"] != indexed[r["id"]] for r in decisions):
        raise ValueError("Inconsistent short results")
    for r in plan["requests"]:
        for policy, entry in r["selected"].items():
            key = decision["recommended"] if policy == "recommended" else policy
            short_pick = indexed[r["id"]][key]
            if (
                any(short_pick[k] != v for k, v in entry.items())
                or r["sequences"][policy] != short_pick["actions"]
            ):
                raise ValueError("Changed full-cycle placements")
    cycles.check(pq.ParquetFile(folder / "cycles.parquet").read(), plan, long)
    for role in ("train", "validation", "play", "test"):
        paths = [folder / (k + ".parquet") for k, label in INPUTS.items() if label == role]
        parents = rows if role == "test" else q.originals(role)
        if role == "play":
            parents = q.pick_play(parents, cfg)
        verify_split(paths, parents, role, replay=replay)
        if role == "test":
            for r in examples(paths):
                info = json.loads(r.details)
                prefix = indexed[info["parent"]][decision["recommended"]]["actions"][
                    : len(info["codes"])
                ]
                if info["codes"] != prefix:
                    raise ValueError("Different recommended history")
    return files


def build(dest, plan, data, short, long):
    if dest.exists():
        raise FileExistsError("Choose an unused revision export directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "archive"
        folder.mkdir()
        for name in ("play", "fit", "test"):
            shutil.copyfile(QUESTIONS / f"{name}.json", folder / f"{name}.json")
        for name in ("short", "long", "plan"):
            atomic_json(folder / f"{name}.json", dict(short=short, long=long, plan=plan)[name])
        shutil.copyfile(ROOT / "parent/receipt.json", folder / "parent.json")
        shutil.copyfile(ROOT / "locked.json", folder / "locked.json")
        for key in (*INPUTS, "test"):
            if key != "recommended":
                shutil.copyfile(QUESTIONS / (key + ".parquet"), folder / (key + ".parquet"))
        decisions = read(outcomes.TEST / "scored.json")
        records = histories(
            examples([folder / "test.parquet"]), decisions, short["selection"]["recommended"]
        )
        write(records, folder / "recommended.parquet")
        table = pa.Table.from_pylist(
            list(comparisons(decisions, short["config"]["test"]["policies"])), schema=POLICY
        )
        pq.write_table(table, folder / "policies.parquet", compression="zstd")
        complete = pa.Table.from_pylist(list(cycles.rows(plan, data)), schema=cycles.SCHEMA)
        pq.write_table(complete, folder / "cycles.parquet", compression="zstd")
        atomic_json(
            folder / "manifest.json",
            dict(files={p.name: digest(p) for p in sorted(folder.iterdir())}),
        )
        validate(folder, replay=True)
        folder.rename(dest)


def add_release(pkg, folder):
    files = validate(folder)
    source = read(folder / "parent.json")["data"]
    held = read(folder / "test.json")
    for role, sha in {**source, "test": held["original"]}.items():
        if pkg.files[f"data/design/{role}/drive.parquet"]["sha256"] != sha:
            raise ValueError("Different parent design requests")
    if (
        read(folder / "plan.json")["cad"]
        != pkg.files["data/cad/reference/reference.parquet"]["sha256"]
    ):
        raise ValueError("Different CAD archive")
    pkg.add(folder / "manifest.json", "provenance/revision/manifest.json")
    for name in META:
        pkg.add(folder / name, "provenance/revision/" + name, sha256=files[name])
    for key, role in INPUTS.items():
        file = key + ".parquet"
        pkg.table("drive_revisions", role, folder / file, sha256=files[file])
    for key, table in (
        ("test", "revision_requests"),
        ("policies", "revision_decisions"),
        ("cycles", "revision_cycles"),
    ):
        file = key + ".parquet"
        pkg.table(table, "test", folder / file, sha256=files[file])
