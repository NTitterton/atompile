"""Additional viscous brake tests for both fixed Cold Ring nominees."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import cold_loads as g
from atompile.fetch import digest

from . import cut_loads as base

m, cfg, encode, search = base.m, base.cfg, base.encode, base.search
OUT, RAW = g.OUT, g.RAW
NOMINAL = Path("reports/cold-ring.json")
LIMIT = 18_000_000


def nominal(pin):
    spec = cfg.settings()
    plan = g.settings(spec)
    if plan["sources"][str(NOMINAL)] != pin:
        raise ValueError("Expected the registered direct Cold Ring result")
    result = json.loads(NOMINAL.read_bytes())
    data = m.common.read(NOMINAL.with_suffix(".json.gz"), m.common.LIMIT)
    names = result["names"]
    if (
        result["archive"] != plan["sources"][str(NOMINAL) + ".gz"]
        or names != g.NAMES
        or result["proposals"] != plan["entries"]
        or result["recorded"] != result["repeated"]
        or result["recorded"] != 512
    ):
        raise ValueError("Wrong nominal trajectories")
    saved = base.aligned([(data, set(names))], names)
    masks = {w: {p: set() for p in g.loads.PANELS} for w in names}
    for row in saved:
        p, _, w, i = row["key"]
        if i != g.loads.MID:
            raise ValueError("Unexpected mid-load data")
        block = g.loads.decode(row, result["drawings"][w]["moment_Da_A2"], spec)
        masks[w][p].update(k for k, v in block.items() if v["ok"])
    for w, both in masks.items():
        if g.loads.mask(set.intersection(*both.values())) != result["results"][w]["passed"]:
            raise ValueError("Changed original launch mask")
    return plan, result, saved


def prepare(pin, simulate):
    plan, result, saved = nominal(pin)
    ref = json.loads(base.OUT.read_bytes())
    _, identity = m.identity(simulate)
    names = g.NAMES
    if (
        ref["kernels"] != identity["kernels"]
        or result["kernels"] != identity["kernels"]
        or set(ref["names"]) & set(names)
        or ref["loads"] != plan["loads_pN_nm"]
        or ref["archive"] != plan["sources"][str(base.RAW)]
    ):
        raise ValueError("Require matching kernels and new wheels")
    drawings = {w: m.p.assembly(w)[1] for w in names}
    if encode(drawings) != encode(result["drawings"]) or any(
        v["mass_mDa"] != g.loads.MASS for v in drawings.values()
    ):
        raise ValueError("Changed nominal candidate")
    return dict(
        identity,
        version="cold-loads-1",
        names=names,
        rules=g.PIN,
        nominal=pin,
        entries=plan["entries"],
        drawings=drawings,
        inputs=hashlib.sha256(encode(saved)).hexdigest(),
        loads=plan["loads_pN_nm"],
        stages=list(g.loads.NEW),
        control=plan["sources"][str(base.OUT)],
        driver=digest(Path(__file__)),
        scoring={q.__name__: digest(Path(q.__file__)) for q in (base, g, g.loads, g.brake_finals)},
    ), saved


def controls():
    original = json.loads(base.OUT.read_bytes())
    study, nom = base.prepare(original["nominal"], False)
    measurements = m.common.read(base.RAW, base.LIMIT)
    if (
        original["payload"] != hashlib.sha256(encode(measurements)).hexdigest()
        or original["inputs"] != hashlib.sha256(encode(nom)).hexdigest()
        or any(study[k] != original[k] for k in study)
    ):
        raise ValueError("Inconsistent prior launches")
    table = g.loads.join(study["drawings"], cfg.settings(), nom, measurements)
    out = {w: table[w] for w in (g.PRIOR, g.UNIFORM)}
    if any(encode(g.loads.rates(v)) != encode(original["scores"][w]) for w, v in out.items()):
        raise ValueError("Original robust scores changed")
    return out


def control(pin):
    stamp, saved = prepare(pin, False)
    data = controls()
    probe = next(iter(saved))
    for row in (probe, saved[-1]):
        base.group(row["key"], row["records"])
    print(
        stamp["entries"],
        len(saved),
        {w: len(g.loads.robust(v)) for w, v in data.items()},
        flush=True,
    )


def inventory(root, phase, study):
    allowed = {base.path(root, phase, key).name for key in g.groups()}
    folder = root / phase
    if not folder.is_dir() or {f.name for f in folder.iterdir()} != allowed:
        raise ValueError("Unexpected groups in measurement run")


def run(phase, root, pin, workers, reserve):
    if (
        phase not in m.PHASES
        or type(workers) is not int
        or not 1 <= workers <= 10
        or root.is_symlink()
        or (root / phase).is_symlink()
    ):
        raise ValueError("Use fresh measurements with one to ten workers")
    if phase == m.PHASES[0] and (root / m.PHASES[1]).exists():
        raise ValueError("Already started the repeat")
    stamp, _ = prepare(pin, True)
    jobs = g.groups()
    if phase == m.PHASES[1]:
        inventory(root, m.PHASES[0], stamp)
        jobs.reverse()
    (root / phase).mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg.budget(root, reserve, 75_000_000)

    def perform(key):
        return base.visit(root, phase, key, stamp, reserve)

    steps = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, n in enumerate(pool.map(perform, jobs), 1):
            steps += n
            if i % 8 == 0:
                print(phase, i, "of", len(jobs), "groups", steps, "steps", flush=True)
    inventory(root, phase, stamp)


def collect(root, stamp):
    if root.is_symlink() or {p.name for p in root.iterdir()} != set(m.PHASES):
        raise ValueError("Need exactly two passes")
    for phase in m.PHASES:
        inventory(root, phase, stamp)
    data = []
    for key in g.groups():
        a, b = [base.load(root, p, key, stamp) for p in m.PHASES]
        if encode(a) != encode(b):
            raise ValueError("Different saved measurements")
        data.append(dict(key=list(key), records=a))
    return data


def evaluate(stamp, saved, data):
    for row in saved + data:
        base.group(row["key"], row["records"])
    panels = g.join(stamp["drawings"], cfg.settings(), saved, data)
    summary = g.grade(controls(), panels)
    steps = sum(r["result"]["steps"] for row in data for r in row["records"])
    if len(data) != 256 or len(saved) != 64 or any(len(x["records"]) != 8 for x in saved + data):
        raise ValueError("Incomplete load group set")
    return dict(
        **stamp,
        **summary,
        recorded=8 * len(data),
        repeated=8 * len(data),
        reused=8 * len(saved),
        steps=steps,
        payload=hashlib.sha256(encode(data)).hexdigest(),
    )


def archive(phase, root, pin, reserve):
    recording = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or p.exists() == recording for p in (OUT, RAW)
    ):
        raise ValueError("Choose a fresh record or verify the completed trial")
    stamp, saved = prepare(pin, False)
    data = m.common.read(RAW, LIMIT) if phase == "check" else collect(root, stamp)
    outcome = evaluate(stamp, saved, data)
    if recording:
        cfg.budget(RAW.parent, reserve, 2 * LIMIT)
        m.common.save(RAW, data, LIMIT)
    if phase != "check" and encode(m.common.read(RAW, LIMIT)) != encode(data):
        raise ValueError("Different exported groups")
    summary = dict(**outcome, archive=digest(RAW))
    search.src.write_once(OUT, encode(summary), not recording)
    print(OUT, digest(OUT), summary["recorded"], summary["change"], flush=True)
    return summary
