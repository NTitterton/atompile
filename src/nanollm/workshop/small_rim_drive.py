"""Run paired rigid-rotor launches at fixed spacing and fixed swept overlap."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

from atompile import five_loads as grading

from . import small_rim as s

f, c = s.f, s.c
SEAL = "dff55d11eb916eb7e419fe14ceeec2d44ea99e083eaf40dfd6994d3cd05f1eb3"
STAGES = ("measure", "repeat")
LIMIT = 38_000_000
ROOT = Path("runs/small-rim-motion")


def previous():
    """The original 256 starts here have already been graded for the full-size rims."""
    doc = s.read(f.REUSED)
    if s.digest(f.REUSED) != s.settings()["inputs"][str(f.REUSED)]:
        raise ValueError("Different control measurements")
    groups = {}
    for panel, records in doc["measurements"].items():
        for r in records:
            if r["body"] in ("reference", "ring"):
                key = (panel, "963." + r["body"], "fixed", r["tooth"])
                groups.setdefault(key, []).append({k: r[k] for k in ("drive", "start", "result")})
    if len(groups) != 32:
        raise ValueError("Incomplete previous grid")
    for key, data in groups.items():
        group(key, data)
    return groups


def keys(docs):
    for panel in f.settings()["panels"]:
        for tooth in f.settings()["tooth_indices"]:
            for name, entry in docs.items():
                for mount in entry["mounts"]:
                    yield panel, name, mount, tooth


def active(key):
    panel, uid, mount, tooth = key
    pairs, _ = s.fleet()
    if (
        panel not in f.settings()["panels"]
        or uid not in pairs
        or mount not in pairs[uid]
        or type(tooth) is not int
        or tooth not in f.settings()["tooth_indices"]
    ):
        raise ValueError("Invalid small-rim launch group")
    return pairs[uid][mount]


def name(key):
    active(key)
    return ".".join(map(str, key)) + ".json.gz"


def group(key, saved=None):
    panel, uid, mount, tooth = key
    rig = active(key)
    spec = f.mode(panel)
    schedule = f.settings()
    load = schedule["loads_pN_nm"].index(s.settings()["load_pN_nm"])
    if saved is not None and len(saved) != 8:
        raise ValueError("Incomplete launch group")
    rows = []
    for drive, label, case in f.cases(load, tooth):
        result = (
            s.rows.launch(rig, case, spec, drive) if saved is None else saved[len(rows)]["result"]
        )
        s.rows.check(rig, case, spec, drive, result)
        grading.measure(
            dict(key=[panel, uid, load, tooth, drive, label], result=result),
            schedule,
            rig.machine.follower.inertia,
        )
        rows.append(dict(drive=drive, start=label, result=result))
    if saved is not None and c.encode(rows) != c.encode(saved):
        raise ValueError("Different launch assignment")
    return rows


def identity(pin, *, simulate):
    if pin != SEAL:
        raise ValueError("Use the original 76 mountings")
    plan = s.sealed(pin)
    kernels = s.read(f.REUSED)["kernels"]
    if simulate:
        env = f.seal(s.settings()["inputs"][str(f.DRAWINGS)])
        if env["kernels"] != kernels:
            raise ValueError("Launch kernels changed")
    protocol = dict(
        version="small-rim-drives-v1",
        plan=pin,
        protocol=s.PIN,
        kernels=kernels,
        load_pN_nm=s.settings()["load_pN_nm"],
        source={
            **plan["source"],
            __name__: s.digest(Path(__file__)),
            grading.__name__: s.digest(Path(grading.__file__)),
        },
    )
    return plan, protocol


def read(path, limit):
    if path.is_symlink() or path.stat().st_size > limit:
        raise ValueError("Invalid motion file")
    with gzip.open(path, "rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Oversized motion file")
    data = json.loads(raw)
    if c.encode(data) != raw:
        raise ValueError("Invalid launch encoding")
    return data


def save(path, obj, limit):
    raw = c.encode(obj)
    if len(raw) > limit or path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Unexpected motion destination or size")
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(gzip.compress(raw, compresslevel=6, mtime=0))
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def stored(root, phase, identity, key):
    if phase not in STAGES or root.is_symlink() or (root / phase).is_symlink():
        raise ValueError("Unexpected output location")
    data = read(root / phase / name(key), f.LIMIT)
    if data != dict(run=identity, phase=phase, key=list(key), records=data["records"]):
        raise ValueError("Different launch conditions")
    return group(key, data["records"])


def visit(root, phase, key, stamp, reserve, old):
    if phase not in STAGES or root.is_symlink() or (root / phase).is_symlink():
        raise ValueError("Invalid stage or folder")
    ref = old.get(key)
    if phase == "measure" and ref is not None:
        return 0
    if phase == "repeat" and ref is None:
        ref = stored(root, "measure", stamp, key)
    path = root / phase / name(key)
    if not path.exists():
        f.budget(root, reserve, 8_000_000)
        items = group(key)
        save(path, dict(run=stamp, phase=phase, key=list(key), records=items), f.LIMIT)
    checked = stored(root, phase, stamp, key)
    if ref is not None and c.encode(checked) != c.encode(ref):
        raise ValueError("Motion replay disagrees with first run")
    return sum(x["result"]["steps"] for x in checked)


def inventory(root, phase, jobs, old):
    folder = root / phase
    expected = {name(k) for k in jobs if phase == "repeat" or k not in old}
    if (
        phase not in STAGES
        or root.is_symlink()
        or folder.is_symlink()
        or {p.name for p in folder.iterdir()} != expected
    ):
        raise ValueError("Extra or missing motion group")


def run(pin, root, phase, reserve, workers):
    if phase not in STAGES or root.is_symlink() or (root / phase).is_symlink():
        raise ValueError("Bad group phase or destination")
    plan, protocol = identity(pin, simulate=True)
    old = previous()
    jobs = list(keys(plan["drawings"]))
    if (
        len(jobs) * 8 != plan["launches"]
        or len(old) * 8 != plan["prior_launches"]
        or not set(old) <= set(jobs)
    ):
        raise ValueError("Unmatched schedule")
    if phase == "repeat":
        inventory(root, "measure", jobs, old)
    (root / phase).mkdir(exist_ok=True, parents=True)
    f.budget(root, reserve, 90_000_000)

    def start(k):
        return visit(root, phase, k, protocol, reserve, old)

    count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, total in enumerate(pool.map(start, jobs), 1):
            count += total
            if not i % 8 or i == len(jobs):
                print(phase, i, "of", len(jobs), "launch groups", count, "steps", flush=True)
    inventory(root, phase, jobs, old)
    print("complete", phase, len(jobs), count)


def collect(root, plan, identity, old):
    jobs = list(keys(plan["drawings"]))
    for phase in STAGES:
        inventory(root, phase, jobs, old)
    results = []
    for key in jobs:
        first = old[key] if key in old else stored(root, "measure", identity, key)
        repeat = stored(root, "repeat", identity, key)
        if c.encode(first) != c.encode(repeat):
            raise ValueError("Different launch repeats")
        results.append(dict(key=list(key), records=first))
    return results


def confirm(plan, identity, old, results):
    steps = 0
    for key, item in zip(keys(plan["drawings"]), results, strict=True):
        if (
            set(item) != {"key", "records"}
            or item["key"] != list(key)
            or key in old
            and old[key] != item["records"]
        ):
            raise ValueError("Different schedule or reference")
        rows = group(key, item["records"])
        steps += sum(x["result"]["steps"] for x in rows)
    if len(old) * 8 != plan["prior_launches"] or len(results) * 8 != plan["launches"]:
        raise ValueError("Different counts")
    return dict(
        **identity,
        groups=len(results),
        launches=len(results) * 8,
        prior=len(old) * 8,
        steps=steps,
        repeated=len(results) * 8,
        payload=hashlib.sha256(c.encode(results)).hexdigest(),
    )


def archive(pin, root, reserve, action, *, target=s.TEST, records=s.LAUNCHES):
    if action not in ("pack", "verify", "check") or any(p.is_symlink() for p in (target, records)):
        raise ValueError("Unexpected archive request")
    plan, stamp = identity(pin, simulate=False)
    old = previous()
    data = read(records, LIMIT) if action == "check" else collect(root, plan, stamp, old)
    report = confirm(plan, stamp, old, data)
    if action == "pack":
        if target.exists() or records.exists():
            raise ValueError("Choose fresh archive paths")
        f.budget(records.parent, reserve, LIMIT + 2_000_000)
        save(records, data, LIMIT)
        with target.open("x") as fobj:
            json.dump(report, fobj, indent=2, allow_nan=False)
            fobj.write("\n")
    if report != s.read(target) or (action != "check" and read(records, LIMIT) != data):
        raise ValueError("Changed motion archive")
    print("paired", report["launches"], "starts", s.digest(target), flush=True)
    return data
