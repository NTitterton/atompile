"""Recover the complete-turn schedule and recompute request grades from a snapshot alone."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import full_package as pack
import numpy as np
import pyarrow as pa
import turn_labels as labels
import turn_results as scoring
from check_release import verify_files

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint as prompt_id
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

store = pack.store
menu = pack.menu
rt = menu.rt


def origin(archive, name):
    return referenced(archive.root, archive.files, "provenance/" + name)


def metadata(archive):
    for path in (menu.CONFIG, store.POLICY, rt.CFG, store.sim.RECEIPT):
        if digest(path) != digest(origin(archive, path.name)):
            raise ValueError("Wrong physics or prompt schedule")
    reports = {}
    for k in ("states", "short", *menu.SPLITS):
        doc = json.loads(origin(archive, f"full-{k}.json").read_bytes())
        if doc["protocol"] != digest(store.POLICY):
            raise ValueError("Incompatible schedule")
        if k in menu.SPLITS and (
            doc["plan"]["schedule"] != store.sim.PIN or doc["plan"]["split"] != k
        ):
            raise ValueError("Incorrect simulation split")
        reports[k] = doc
    if json.loads(origin(archive, "actions.json").read_bytes()) != pack.actions(reports["states"]):
        raise ValueError("Mismatched menu or physical conditions")
    return reports


def check_inputs(archive, role, docs):
    short = docs["short"]["roles"][role]
    states = docs["states"]["roles"][role]
    prompts = ta.read(archive, role, "prompts")
    ids = prompts["id"].to_pylist()
    rows = prompts.to_pylist()
    for name, cert in (
        ("prompts", states["prompts"]),
        ("states", states["states"]),
        ("short", short["short"]),
    ):
        t = prompts if name == "prompts" else ta.read(archive, role, name)
        if any(cert[k] != v for k, v in store.info(t, name).items()) or t["id"].to_pylist() != ids:
            raise ValueError("Input values changed")
        if name == "states":
            v = ta.unpack(name, t, ids)
            if ta.signature(v["hidden"]) != states["state_sha256"]:
                raise ValueError("Hidden vectors do not match the GPT-OSS input record")
        if name == "short":
            v = ta.unpack(name, t, ids)
            summary = labels.counts(v["passed"], v["delivery"])
            if any(short[k] != summary[k] for k in ("passes", "grades", "placements", "feasible")):
                raise ValueError("Incompatible short horizon")
    if (
        any(r["id"] != prompt_id(r["prompt"]) for r in rows)
        or states["source"]["sha256"] != store.settings()["inputs"][role]
    ):
        raise ValueError("Wrong original prompt or forward-pass identity")
    if role == "test":
        scoring.verify_rows(rows)
    elif any(r["position"] is not None or r["cohort"] != role for r in rows):
        raise ValueError("Unexpected fitting cohort")
    return rows


def reconstruct(archive, rows, split, receipt):
    """Build indices by first appearance in the requests and compare the physical table."""
    brief = tuple(rt.MovingBrief(**json.loads(r["details"])) for r in rows)
    if any(
        b.mesh != r["mesh"] or b.mesh not in rt.GEARS[split]
        for b, r in zip(brief, rows, strict=True)
    ):
        raise ValueError("Wrong machine group")
    moves, representative, links = menu.assignment(brief, menu.settings()[1])
    tokens = tuple(k.token for k in moves)
    data = menu.Menu(split, (), (), {}, brief, moves, representative, links, tokens)
    table = pa.Table.from_batches(list(archive.batches("motions", split)))
    if (
        table.schema != labels.MOTIONS
        or tuple(table["token"].to_pylist()) != tokens
        or len(set(tokens)) != len(tokens)
        or receipt["plan"]["summary"]["settings"] != fingerprint(tokens)
        or table.num_rows != receipt["motions"]["rows"]
    ):
        raise ValueError("Wrong ordered motion table")
    status = dict(Counter(table["status"].to_pylist()))
    steps = sum(table["steps"].to_pylist())
    if steps != receipt["steps"] or status != receipt["statuses"]:
        raise ValueError("Changed physical results")

    # Rebuild fields and verify work, travel, timing and completion independently of storage.
    def stream():
        for batch in table.to_batches(max_chunksize=512):
            yield from batch.to_pylist()

    for i, (row, key) in enumerate(zip(stream(), moves, strict=True)):
        raw = menu.tables.checks.measured(row, key)
        rt.regrade(raw, key, data.brief(i), menu.geometry(key.mesh))
    return data, table, dict(motions=len(moves), steps=steps, statuses=status)


def verify(a):
    if not a.sha256 or len(a.sha256) != 64:
        raise ValueError("Pass the trusted manifest hash")
    verify_files(a.snapshot, a.sha256)
    archive = Snapshot(a.snapshot, sha256=a.sha256)
    docs = metadata(archive)
    seen = set()
    results = {}
    for split in menu.SPLITS:
        by_role = {role: check_inputs(archive, role, docs) for role in menu.ROLES[split]}
        rows = [r for items in by_role.values() for r in items]
        ids = {r["id"] for r in rows}
        if len(ids) != len(rows) or ids & seen:
            raise ValueError("Overlapping requests")
        seen.update(ids)
        data, t, info = reconstruct(archive, rows, split, docs[split])
        flags, y = labels.grade(data, t)
        roles = {}
        start = 0
        for role, batch in by_role.items():
            dst = slice(start, start + len(batch))
            ref = docs[split]["roles"][role]
            compact = ta.read(archive, role, "cycles")
            values = ta.unpack("cycles", compact, [r["id"] for r in batch])
            if (
                not np.array_equal(values["motion"], data.links[dst])
                or not np.array_equal(values["passed"], flags[dst])
                or not np.array_equal(values["delivery"], y[dst])
                or any(ref["cycles"][k] != v for k, v in store.info(compact, "cycles").items())
            ):
                raise ValueError("First-use addresses, pass flags or credit changed")
            scoring.assess_failures(batch, values, t)
            summary = labels.counts(flags[dst], y[dst])
            if any(v != ref[k] for k, v in summary.items()):
                raise ValueError("Different request totals")
            # Replay one independent legal match for every request in both roles.
            game = ta.Game(tuple(batch), y[dst], flags[dst])
            for i in range(len(game)):
                left, right = ta.CODES[i % ta.N], ta.CODES[(31 + i * 17) % ta.N]
                first, second = (game.match(i, x, z) for x, z in ((left, right), (right, left)))
                if first[0] != second[0][::-1] or first[1] != second[1][::-1]:
                    raise ValueError("Asymmetric payoffs")
            roles[role] = summary
            start = dst.stop
        results[split] = dict(**info, roles=roles)
        print(split, info, flush=True)
    return dict(
        dataset=archive.sha256,
        questions=len(seen),
        motions=sum(r["motions"] for r in results.values()),
        grades=sum(r["grades"] for section in results.values() for r in section["roles"].values()),
        steps=sum(r["steps"] for r in results.values()),
        splits=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.snapshot.resolve()):
        p.error("Keep checks outside the original snapshot")
    pa.set_cpu_count(1)
    result = verify(args)
    atomic_json(args.out, result)
    print(result["questions"], result["motions"], result["grades"])
