"""Assemble Five Loads from checked groups. Retain all failures and replay a fixed sample."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from atompile import five_loads as g
from atompile.fetch import digest
from nanollm.workshop import five_loads as f

if __package__:
    from . import body_drives as first
else:
    import body_drives as first

PLAN = "e0e188b217c456f534359af284c4f7939e6f73307d3a6f669fb3ba3eb56ade42"
PREVIOUS = "b9e09cdcd47b5ceb42ce84f4f6296b08015164b6d101bbf028f493f4ae93107b"
STATIC = {
    "body-settled.json": "cdc9c56a5f5e1901291b1fbfad492d976cc8542845c987b0e7417b4e9b24202a",
    "body-endpoints.json": "51f7d859ed5ff7aa0e29849deab05c079928f2b3d83d773085584455894c24f8",
    "body-paths-twist.json": "2753040467789900a21529e5bf43b0a55f8e5cee23be3852cd0440dd5ef26180",
}
DEFAULT = Path("reports/five-loads.json.gz")
SUMMARY = Path("reports/five-loads.json")
LIMIT = 30_000_000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, expected):
    if path.is_symlink() or digest(path) != expected:
        raise ValueError("Changed source " + path.name)
    return json.loads(path.read_bytes())


def stiffness():
    """Read only the independent static measurements. No motion grade uses them."""
    known, ellipses, topology = [pinned(Path("reports") / p, h) for p, h in STATIC.items()]
    ratios = {name: pair["stiffness"] for name, pair in known["results"].items()}
    for result, name in (("ring", "spring-ring"), ("selected", "spring-varied")):
        ratios[name] = ellipses["results"][result]["stiffness"]["final"]
    top = json.loads(Path("reports/body-topology.json").read_bytes())
    for arm, groups in top["searches"].items():
        for seed, entry in groups.items():
            choice = entry["choice"]
            ratios[arm + "-" + seed] = (
                None
                if choice is None
                else topology["measurements"][choice["carbon_sha256"]]["stiffness"]["final"]
            )
    if set(ratios) | {"intact"} != set(f.settings()["bodies"]):
        raise ValueError("Different drawings")
    ref = ratios["reference"][0]["torque_eV_per_rad2"]
    static = {"intact": dict(status="unmeasured")}
    for name, readings in ratios.items():
        if not readings or not all(r["valid"] for r in readings):
            static[name] = dict(status="unresolved")
            continue
        if [q["half_width_deg"] for q in readings] != [0.1, 0.2]:
            raise ValueError("Different twists")
        value = readings[0]["torque_eV_per_rad2"] / ref
        static[name] = dict(retained=value, status="met" if value >= 0.8 else "below")
    return static


def previous(plan):
    old = first.report(pinned(f.REUSED, PREVIOUS))
    index = {}
    for panel, records in old["measurements"].items():
        for r in records:
            i = f.settings()["loads_pN_nm"].index(old["load_pN_nm"])
            key = (panel, r["body"], i, r["tooth"])
            index.setdefault(key, []).append({k: r[k] for k in ("drive", "start", "result")})
    if sum(map(len, index.values())) != plan["reused"] or any(not f.prior(k) for k in index):
        raise ValueError("Wrong prior launch set")
    return old["kernels"], index


def all_keys():
    for panel in f.settings()["panels"]:
        yield from f.jobs(panel, True)


def flatten(key, records):
    for item in records:
        yield dict(key=[*key, item["drive"], item["start"]], result=item["result"])


def read_groups(root, proof, prior):
    expected = {f.filename(k) for k in all_keys() if not f.prior(k)}
    if root.is_symlink() or any((root / q).is_symlink() for q in f.settings()["panels"]):
        raise ValueError("Unexpected data link")
    observed = {str(p.relative_to(root)) for p in root.glob("*/*.json.gz")}
    if observed != expected:
        raise ValueError("Missing or unexpected data group")
    for key in all_keys():
        if f.prior(key):
            records = f.group(key, prior[key])
        else:
            records = f.check_file(root / f.filename(key), key, proof)
        yield from flatten(key, records)


def check_records(records, prior):
    """Verify each row without simulator calls or private scratch files."""
    at = 0
    for key in all_keys():
        group = records[at : at + 8]
        if len(group) != 8:
            raise ValueError("Short group")
        if f.prior(key):
            saved = prior[key]
        else:
            saved = [dict(start=r["key"][5], drive=r["key"][4], result=r["result"]) for r in group]
        recovered = list(flatten(key, f.group(key, saved)))
        if f.c.encode(recovered) != f.c.encode(group):
            raise ValueError("Changed record or assignment")
        at += 8
    if at != len(records):
        raise ValueError("Unexpected launch")


def samples(records, plan):
    tasks = []
    for r in records:
        panel, name, i, tooth, drive, start = r["key"]
        if (drive, tooth, start) not in f.REPLAY:
            continue
        (case,) = [
            case for drv, label, case in f.cases(i, tooth) if drv == drive and start == label
        ]
        tasks.append((panel, name, drive, case, r))
    if len(tasks) != plan["replays"] or len({tuple(q[4]["key"]) for q in tasks}) != len(tasks):
        raise ValueError("Incomplete replay panel")
    return tasks


def replay(task):
    panel, name, drive, case, r = task
    rig = f.fleet()[name]
    spec = f.mode(panel)
    actual = f.rows.launch(rig, case, spec, drive)
    f.rows.check(rig, case, spec, drive, actual)
    if f.c.encode(actual) != f.c.encode(r["result"]):
        raise ValueError("Different replay " + str(r["key"]))
    return actual["steps"]


def validate(records, plan, workers):
    tasks = samples(records, plan)
    report = dict(
        launches=len(tasks),
        steps=sum(t[4]["result"]["steps"] for t in tasks),
        records_sha256=sha(f.c.encode([t[4] for t in tasks])),
    )
    if workers:
        # Always recompute, without substituting or averaging the new results.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            steps = 0
            for i, count in enumerate(pool.map(replay, tasks), 1):
                steps += count
                if i % 8 == 0 or i == len(tasks):
                    print("repeated", i, "of", len(tasks), "starts", steps, "steps", flush=True)
        if steps != report["steps"]:
            raise ValueError("Different replay count")
    return report


def assemble(records, kernels):
    return dict(
        version="five-loads-raw-v1",
        plan_sha256=PLAN,
        previous_sha256=PREVIOUS,
        kernels=kernels,
        measurements=records,
    )


def unpack(raw, kernels, prior):
    if len(raw) > LIMIT:
        raise ValueError("Oversized measurements")
    records = json.loads(raw)["measurements"]
    if f.c.encode(assemble(records, kernels)) != raw:
        raise ValueError("Changed headers or encoding")
    check_records(records, prior)
    return records


def measurement_file(path):
    if path.is_symlink() or path.stat().st_size > LIMIT:
        raise ValueError("Invalid stored measurements")
    with gzip.open(path, "rb") as src:
        raw = src.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized measurements")
    return raw


def counts(rows):
    by = {}
    for drive in ("speed", "torque"):
        sub = [r["result"] for r in rows if r["key"][4] == drive]
        labels = "failed" if drive == "speed" else "failures"
        by[drive] = dict(
            launches=len(sub),
            passed=sum(r["admissible"] for r in sub),
            statuses=dict(Counter(r["status"] for r in sub)),
            causes=dict(Counter(c for r in sub for c in r[labels])),
            steps=sum(r["steps"] for r in sub),
        )
    return by


def analyze(plan, records, sample, raw_sha, kernels):
    cfg = f.settings()
    grade = g.report(cfg, plan, records)
    return dict(
        version="five-loads-v1",
        plan=PLAN,
        previous=PREVIOUS,
        kernels=kernels,
        static_sources=STATIC,
        scorer=digest(Path(g.__file__)),
        script=digest(Path(__file__)),
        raw_sha256=raw_sha,
        launches=len(records),
        steps=sum(r["result"]["steps"] for r in records),
        prior_steps=sum(r["result"]["steps"] for r in records if f.prior(r["key"][:4])),
        repeated=sample,
        counts={
            panel: counts([r for r in records if r["key"][0] == panel]) for panel in cfg["panels"]
        },
        static=stiffness(),
        services=grade,
    )


def store(path, contents):
    if path.is_symlink():
        raise ValueError("Unexpected link")
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def run(args):
    plan = pinned(f.DRAWINGS, PLAN)
    kernels, prior = previous(plan)
    if args.check:
        if f.plan() != plan:
            raise ValueError("Changed plan")
        raw = measurement_file(args.data)
        records = unpack(raw, kernels, prior)
    else:
        proof = f.seal(PLAN)
        if proof["kernels"] != kernels:
            raise ValueError("Changed kernels")
        if args.record:
            if (
                args.data.exists()
                or args.summary.exists()
                or args.data.resolve() == args.summary.resolve()
            ):
                raise ValueError("Choose unused output paths")
            for path in (args.data, args.summary):
                f.budget(path.parent, args.reserve_gb, LIMIT)
        records = list(read_groups(args.root, proof, prior))
        raw = f.c.encode(assemble(records, kernels))
        if len(raw) > LIMIT:
            raise ValueError("Oversized data")
        if not args.record and raw != measurement_file(args.data):
            raise ValueError("Changed launches")
    sample = validate(records, plan, None if args.check else args.workers)
    report = analyze(plan, records, sample, sha(raw), kernels)
    summary = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    if args.record:
        store(args.data, gzip.compress(raw, compresslevel=9, mtime=0))
        if raw != measurement_file(args.data):
            raise ValueError("Data round trip")
        store(args.summary, summary)
    if args.summary.is_symlink() or args.summary.read_bytes() != summary:
        raise ValueError("Different summary")
    print(
        report["launches"],
        "launches",
        report["steps"],
        "steps",
        report["repeated"]["launches"],
        "replays",
    )
    print("data", digest(args.data), "summary", digest(args.summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument(
        "--check", action="store_true", help="Use public measurements, without relaunching them"
    )
    mode.add_argument(
        "--verify", action="store_true", help="Verify source groups and relaunch the replay panel"
    )
    p.add_argument("--data", type=Path, default=DEFAULT)
    p.add_argument("--summary", type=Path, default=SUMMARY)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--root", type=Path, default=f.ROOT)
    run(p.parse_args())


if __name__ == "__main__":
    main()
