"""Drive the same indexed gears at the four remaining settings of the Five Loads grid."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import cut_loads as g
from atompile.fetch import digest

from . import cut_finals as finals

m = finals.m
search = finals.search
cfg = m.f
encode = finals.encode
OUT = Path("reports/cut-loads.json")
RAW = OUT.with_name(OUT.name + ".gz")
LIMIT = 46_000_000


def earlier():
    return (g.finals.grade.REFERENCE, g.c.PREVIOUS)


def aligned(ledger, names):
    """Discard the designs not being compared and attach the nominal load index."""
    saved = {}
    for rows, expected in ledger:
        found = set()
        for row in rows:
            key = tuple(row["key"])
            if key[2] not in expected:
                continue
            if key in saved or set(row) != {"key", "records"}:
                raise ValueError("Duplicate nominal measurements")
            saved[key] = dict(key=[*key, g.MID], records=row["records"])
            found.add(key)
        if found != set(g.old.cases(sorted(expected))):
            raise ValueError("Incomplete nominal grid")
    if set(saved) != set(g.old.cases(names)):
        raise ValueError("Inconsistent nominal rosters")
    return [saved[key] for key in g.old.cases(names)]


def controls():
    """Read and validate the two old controls, also usable before the new finals."""
    g.settings(cfg.settings())
    a, b = earlier()
    baseline = finals.historical()
    original = m.common.read(m.LAUNCHES, m.common.LIMIT)
    prior = m.common.read(finals.previous.RECORDS, m.common.LIMIT)
    return [(original, {a}), (prior, {b})], {a: baseline[1], b: baseline[0]}


def calibration():
    """Check the new reader and launch grid against all 512 older measurements."""
    ledger, reference = controls()
    names = sorted(reference)
    rows = aligned(ledger, names)
    saved = {w: {p: {} for p in g.PANELS} for w in names}
    for item in rows:
        p, _, w, _ = item["key"]
        group(item["key"], item["records"])
        inertia = m.p.assembly(w)[1]["moment_Da_A2"]
        saved[w][p].update(g.decode(item, inertia, cfg.settings()))
    for name in names:
        if g.passed(saved[name]) != g.passed(reference[name]):
            raise ValueError("The prior pass sets changed")
        for panel in g.PANELS:
            for key, row in saved[name][panel].items():
                previous = reference[name][panel][key]
                if any(row[k] != v for k, v in previous.items()):
                    raise ValueError("The earlier measured values changed")
    print("checked", len(rows) * 8, [len(g.passed(saved[w])) for w in names], flush=True)
    return rows


def prepare(pin, simulate):
    if finals.OUT.is_symlink() or digest(finals.OUT) != pin:
        raise ValueError("Expected the published nominal launch report")
    ledger, ref = controls()
    details = finals.archive("check", None, digest(g.c.SELECTION), None)
    _, identity = m.identity(simulate)
    if details["kernels"] != identity["kernels"] or set(details["names"]) & set(ref):
        raise ValueError("Changed direct motion or earlier reference reused as proposal")
    names = sorted(set(details["names"]) | set(ref))
    g.validate_names(names)
    ledger.append((m.common.read(finals.RAW, m.common.LIMIT), set(details["names"])))
    saved = aligned(ledger, names)
    drawings = {w: m.p.assembly(w)[1] for w in names}
    if any(v["mass_mDa"] != g.MASS or v["name"] != w for w, v in drawings.items()) or any(
        encode(drawings[k]) != encode(v) for k, v in details["drawings"].items()
    ):
        raise ValueError("Different assemblies")
    stamp = {
        **identity,
        "version": "cut-loads-1",
        "names": names,
        "rules": g.PIN,
        "nominal": pin,
        "proposals": details["proposals"],
        "drawings": drawings,
        "inputs": hashlib.sha256(encode(saved)).hexdigest(),
        "loads": list(g.LOADS),
        "stages": list(g.NEW),
        "driver": digest(Path(__file__)),
        "grading": digest(Path(g.__file__)),
    }
    return stamp, saved


def group(key, saved=None):
    """Apply the original mount and both drive schedules at the named brake setting."""
    g.keycheck(key, nominal=saved is not None)
    panel, j, name, i = key
    tooth, _, clock = g.old.indices(j)
    mode = cfg.mode(panel)
    gear = m.p.assembly(name)[0]
    rig = m.Rig(name, gear, j)
    if saved is not None and len(saved) != 8:
        raise ValueError("Need eight starts per opening")
    records = []
    for motor, state, case in cfg.cases(i, tooth):
        if abs(case["load_pn_nm"]) != g.LOADS[i]:
            raise ValueError("Different brake")
        raw = (
            m.m.rows.launch(rig, case, mode, motor)
            if saved is None
            else saved[len(records)]["result"]
        )
        m.m.rows.check(rig, case, mode, motor, raw)
        if (motor == "torque" or raw["status"] != "unseated") and raw["clock"] != clock:
            raise ValueError("Different engaged teeth")
        records.append(dict(drive=motor, start=state, result=raw))
    if saved is not None and encode(records) != encode(saved):
        raise ValueError("Different nominal start order or side information")
    g.decode(dict(key=list(key), records=records), gear.follower.inertia, cfg.settings())
    return records


def path(root, phase, key):
    if phase not in m.PHASES or root.is_symlink() or (root / phase).is_symlink():
        raise ValueError("Invalid multi-load run")
    g.keycheck(key)
    target = root / phase / (".".join(map(str, key)) + ".json.gz")
    if target.is_symlink():
        raise ValueError("Invalid destination")
    return target


def load(root, phase, key, study):
    doc = m.common.read(path(root, phase, key), cfg.LIMIT)
    if encode(doc) != encode(dict(phase=phase, key=list(key), study=study, records=doc["records"])):
        raise ValueError("Launch identity changed")
    return group(key, doc["records"])


def visit(root, phase, key, study, reserve):
    dest = path(root, phase, key)
    ref = load(root, m.PHASES[0], key, study) if phase == m.PHASES[1] else None
    if not dest.exists():
        cfg.budget(root, reserve, 6_000_000)
        data = group(key)
        m.common.save(dest, dict(phase=phase, key=list(key), study=study, records=data), cfg.LIMIT)
    current = load(root, phase, key, study)
    if ref is not None and encode(ref) != encode(current):
        raise ValueError("Repeated launch differs")
    return sum(t["result"]["steps"] for t in current)


def inventory(root, phase, study):
    allowed = {path(root, phase, key).name for key in g.groups(study["names"])}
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
    stamp, _ = prepare(pin, True)
    jobs = g.groups(stamp["names"])
    if phase == m.PHASES[1]:
        inventory(root, m.PHASES[0], stamp)
        jobs.reverse()
    (root / phase).mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg.budget(root, reserve, 75_000_000)

    def perform(key):
        return visit(root, phase, key, stamp, reserve)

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
    for key in g.groups(stamp["names"]):
        a, b = [load(root, p, key, stamp) for p in m.PHASES]
        if encode(a) != encode(b):
            raise ValueError("Different saved measurements")
        data.append(dict(key=list(key), records=a))
    return data


def evaluate(stamp, saved, data):
    for row in saved + data:
        group(row["key"], row["records"])
    panels = g.join(stamp["drawings"], cfg.settings(), saved, data)
    summary = g.report(panels, stamp["proposals"])
    steps = sum(r["result"]["steps"] for row in data for r in row["records"])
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
