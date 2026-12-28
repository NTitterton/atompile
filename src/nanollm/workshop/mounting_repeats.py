"""Independent repeats of 128 paired training games. No access to policy choices."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN
from nanollm.rival import game, league

from . import cache, shims
from . import shim_resolution as original
from . import tooth_rows as rows

CONFIG = game.ROOT / "configs/mounting-repeats.json"
PIN = "304fbae8a196328aa37d1b3cbee6f0f0f1f195fa4985f9f75f69eada976cb4ec"
ROOT = Path("runs/mounting-repeats")
REPORT = Path("reports/mounting-repeats.json")
NEW = ("half", "quarter", "long", "deep")
EARLIER = ("train", "resolution")
LIMITS = ("support", "clearance", "phase")


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Unexpected mounting repeat plan")
    document = json.loads(CONFIG.read_bytes())
    if (
        document["study"] != shims.PIN
        or tuple(document["existing"]) != EARLIER
        or tuple(document["additional"]) != NEW
        or list(original.indices()) != list(range(4, 132))
        or document["first"] != 4
    ):
        raise ValueError("Wrong source study")
    return document


def panel(name):
    if name in EARLIER:
        return settings()["existing"][name]
    if name not in NEW:
        raise ValueError("Expected a training repeat")
    return settings()["additional"][name]


def indices(name):
    first = settings()["first"]
    return range(first, first + panel(name)["count"])


def mode(name):
    return {k: panel(name)[k] for k in ("pitches", "dt")}


def filename(index):
    return f"site-{index:04d}.json.gz"


def training_inputs(source):
    """Authenticate both training panels as full ordered lists before launching."""
    expected = settings()["source"]
    if digest(original.REPORT) != expected:
        raise ValueError("Different resolution report")
    doc = json.loads(original.REPORT.read_bytes())
    if (
        doc["plan"] != original.schedule()
        or mode("train") != shims.mode("train")
        or mode("resolution") != doc["plan"]["mode"]
    ):
        raise ValueError("Mismatched resolution study")
    shims.study.compatible(doc["host"])
    hashes = {}
    for name, key in zip(EARLIER, ("coarse", "fine"), strict=True):
        hashes[name] = {i: digest(source / name / filename(i)) for i in indices(name)}
        if fingerprint(list(hashes[name].values())) != doc[key]:
            raise ValueError("Changed training sample")
    return hashes, doc["host"]


def plan(name):
    if name not in NEW:
        raise ValueError("Cannot write a training record")
    picked = [shims.sites()["train"][i] for i in indices(name)]
    builds = [shims.choices(s) for s in picked]
    return dict(
        protocol=PIN,
        module=digest(Path(__file__)),
        source=settings()["source"],
        stage=name,
        mode=mode(name),
        sites=list(indices(name)),
        inputs=fingerprint([s.vector for s in picked]),
        menus=fingerprint([[b.vector for b in menu] for menu in builds]),
        launches=8 * sum(len(set(menu)) for menu in builds),
    )


def first(mask):
    """First sampled crossing, including step zero."""
    return int(np.argmax(mask)) if np.any(mask) else None


def windows(result, trace):
    """Use one 48-pitch torque trajectory for both observation windows."""
    if trace is None:
        if result["status"] != "unseated":
            raise ValueError("Missing torque trajectory")
        return None
    n = result["requested_steps"]
    end = result["steps"]
    if result["pitches"] != 48 or n < 2 or trace.shape != (end + 1, 14) or end > n:
        raise ValueError("Invalid observation grid")
    y = trace[:, 2]

    def at(pitch):
        j, rem = divmod(n * pitch, 48)
        if j > end or j == end and rem:
            return None
        return float(y[j] if not rem else y[j] + (y[j + 1] - y[j]) * (rem / 48))

    fx, fy, fz = trace[:, 7:10].T
    reaction = np.sqrt(fx * fx + fy * fy + fz * fz) * EV_PER_ANGSTROM_TO_NN
    return dict(
        angles=[at(p) for p in (8, 16, 24, 48)],
        support=first(reaction > result["request"]["support_nn"]),
        clearance=first(trace[:, 12] < 0.68),
        phase=first(np.abs(trace[:, 13]) > 0.30),
    )


def speeds(result, extra):
    """Check missing observations, crossing flags and final speed against the full grade."""
    if result["status"] == "unseated":
        if extra is not None:
            raise ValueError("Unseated run has observations")
        return [None, None]
    if (
        not isinstance(extra, dict)
        or set(extra) != {"angles", *LIMITS}
        or len(extra["angles"]) != 4
        or result["pitches"] != 48
    ):
        raise ValueError("Missing observation")
    n, end = result["requested_steps"], result["steps"]
    for key in LIMITS:
        step = extra[key]
        if (step is not None and (type(step) is not int or not 0 <= step <= end)) or (
            step is not None
        ) != (key in result["failures"]):
            raise ValueError("Inconsistent first crossing")
    for p, angle in zip((8, 16, 24, 48), extra["angles"], strict=True):
        if (angle is None) != (n * p > 48 * end) or angle is not None and not math.isfinite(angle):
            raise ValueError("Wrong angle or observation horizon")
    a, b, c, d = extra["angles"]
    scale = -result["target_driver_rad_ps"] * result["ratio"] * result["request"]["pitch_ps"]
    early = None if b is None else (b - a) / (8 * scale)
    late = None if d is None else (d - c) / (24 * scale)
    if late is not None and (
        result["status"] == "completed"
        and not math.isclose(late, result["late_throughput"], rel_tol=1e-11, abs_tol=1e-11)
    ):
        raise ValueError("Late speed disagrees with the solver")
    return [early, late]


def one(design, case, spec, drive):
    extra = None

    def inspect(mesh, request, result, trace):
        nonlocal extra
        shims.study.inspect(mesh, request, result, trace)
        if spec["pitches"] == 48:
            extra = windows(result, trace)

    row = rows.launch(design, case, spec, drive, inspect=inspect)
    return row, extra


def measure(pool, builds, site, spec):
    jobs = [
        {d: [pool.submit(one, b, case, spec, d) for case in site.trials()] for d in rows.DRIVES}
        for b in builds
    ]
    data, observations = [], []
    for block in jobs:
        results = {d: [f.result() for f in batch] for d, batch in block.items()}
        data.append({d: [r[0] for r in batch] for d, batch in results.items()})
        if spec["pitches"] == 48:
            observations.append([r[1] for r in results["torque"]])
    return data, observations


def validate(site, spec, data, observations):
    labels = shims.read_site(site, spec, data)
    if spec["pitches"] == 48:
        for pair, extra in zip(data, observations, strict=True):
            for run, obs in zip(pair["torque"], extra, strict=True):
                speeds(run, obs)
    elif observations:
        raise ValueError("Unexpected observations in a short run")
    return labels


def run(name, *, root=ROOT, source=shims.ROOT, pool=None, reserve=10, emit=None):
    schedule = plan(name)
    spec = schedule["mode"]
    key = fingerprint(schedule)
    prior, original_host = training_inputs(source)
    live = shims.study.identity() if pool is not None else None
    folder = root / name
    total = steps = 0
    hashes = []
    with league.lock(folder, verify=pool is None):
        for i in indices(name):
            site = shims.sites()["train"][i]
            path = folder / filename(i)
            request = dict(plan=key, site=i, prior=[prior[p][i] for p in EARLIER])
            new = not path.exists()
            if new:
                if pool is None:
                    raise ValueError("Missing repeat")
                cache.budget(folder, reserve, 8_000_000)
                builds = list(dict.fromkeys(shims.choices(site)))
                data, observations = measure(pool, builds, site, spec)
                record = dict(request=request, host=live, data=data, observations=observations)
            else:
                record = league.restore(path)
                if live is None:
                    live = record["host"]
            if (
                set(record) != {"request", "host", "data", "observations"}
                or record["request"] != request
                or record["host"] != live
            ):
                raise ValueError("Changed repeat request or numerical build")
            if not hashes:
                shims.study.compatible(live)
                # The corrected cold-start checker is allowed, the binaries and
                # runtime of the paired measurements must remain identical.
                if {**original_host, "code": live["code"]} != live:
                    raise ValueError("Changed simulation binaries or numerical stack")
            labels = validate(site, spec, record["data"], record["observations"])
            if new:
                league.store(path, record)
            hashes.append(digest(path))
            total += len(record["data"]) * 8
            steps += sum(
                r["steps"] for item in record["data"] for group in item.values() for r in group
            )
            if emit is not None:
                emit(name, i, site, record, labels)
            if new:
                print(
                    name,
                    "installation",
                    len(hashes),
                    "of",
                    len(indices(name)),
                    "launches",
                    total,
                    "steps",
                    steps,
                    flush=True,
                )
        if total != schedule["launches"] or set(folder.glob("site-*.json.gz")) != {
            folder / filename(i) for i in indices(name)
        }:
            raise ValueError("Incomplete or extra repeats")
    return dict(
        schedule=schedule, host=live, launches=total, steps=steps, records=fingerprint(hashes)
    )
