"""Widen the numerical travel limit in a separate, isolated compliance experiment."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from . import check_compliance as audit
    from . import lighter_response as light
else:
    import check_compliance as audit
    import lighter_response as light

c = audit.c
FIRST = "2eb72ec81d4d9db54ed1f4368c2e11d45c62b25ac667d3b1bc9baab4a24d2786"
LIMIT_MDEG = 1500
CONTROL = "ring"


@contextmanager
def guard():
    """For this serial diagnostic process only. Leave the original source untouched."""
    saved = c.model.MAX_RADIANS
    if saved != math.radians(0.5):
        raise ValueError("Unexpected original guard")
    try:
        c.model.MAX_RADIANS = math.radians(LIMIT_MDEG / 1000)
        yield
    finally:
        c.model.MAX_RADIANS = saved


def selected(data, lighter):
    entries = []
    for name, grade in data["judgments"].items():
        if any(code == "angle bound" for _, code in grade["invalid"]):
            entries.append(name)
    if not lighter and CONTROL not in entries:
        entries.append(CONTROL)
    return entries


def review(cfg, rows):
    """Replace only the guard check. All physical and convergence tests still apply."""
    q = c.score.assess(cfg, rows)
    missed = [
        [i, reason]
        for i, reason in q["invalid"]
        if reason != "angle bound" or abs(rows[i]["angle_mdeg"]) >= LIMIT_MDEG
    ]
    status = "unresolved" if missed else "failed" if q["failed"] else "passed"
    return {**q, "status": status, "invalid": missed}


def base(lighter, seal):
    cfg, plan = c.inputs()
    source = audit.LIGHTER if lighter else audit.MEASUREMENT
    if c.digest(source) != seal or not lighter and seal != FIRST:
        raise ValueError("Different original measurements")
    data = json.loads(source.read_bytes())
    which = selected(data, lighter)
    if lighter:
        search = light.plan()
        gears, loc = light.drawings(search)
        if data != light.report(cfg, search, loc, data["readings"]):
            raise ValueError("Different nomination")
        jobs = {key: (gears[key], loc[key]["source"]) for key in which}
    else:
        if data != c.report(cfg, plan, light.LIBRARY, data["readings"]):
            raise ValueError("Changed cycle")
        jobs = {key: (c.f.fleet()[key].machine.follower, key) for key in which}
    return data, jobs, cfg


def check(sim, library, rotor, folder, key, rows):
    item = dict(atomic_numbers=rotor.atoms.numbers, positions_angstrom=rotor.atoms.xyz)
    last = first = previous = None
    results = []
    for r in rows:
        raw = c.state_file(folder, key, r["index"]).read_bytes()
        yf = audit.state.array(len(rotor.atoms), raw, r["state_sha256"])
        diagnostics = audit.state.compare(item, r, yf, first, previous)
        audit_record = audit.check_endpoint(sim, library, rotor, r, yf)
        drop = audit.budget(last, r) if last else None
        results.append(dict(**diagnostics, **audit_record, potential_drop_eV=drop))
        last = r
        previous = yf[:, :3]
        if first is None:
            first = previous
    return results


def measure(path, cfg, rotor, key):
    sim = c.Simulator.local()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with guard():
            rows = c.cycle(sim, path, cfg, key, rotor, root)
        states = check(sim, path, rotor, root, key, rows)
    return dict(readings=rows, audit=states)


def result(library, lighter, seal, prior=None):
    data, jobs, cfg = base(lighter, seal)
    if prior is None and c.digest(library) != light.LIBRARY:
        raise ValueError("Different AIREBO build")
    results = {}
    for k, (rotor, parent) in jobs.items():
        print("drawing", k, flush=True)
        item = measure(library, cfg, rotor, parent) if prior is None else prior["cycles"][k]
        rows = item["readings"]
        if len(item["audit"]) != len(rows) or any(
            max(a["energy_error_eV"], a["force_error_eV_A"]) > 2e-6 for a in item["audit"]
        ):
            raise ValueError("Bad state audit")
        first = data["readings"][k]
        results[k] = dict(
            readings=rows,
            audit=item["audit"],
            original=data["judgments"][k]["status"],
            rescored=review(cfg, rows),
            original_guard=c.score.assess(cfg, rows)["status"],
            shift_mdeg=[
                b["angle_mdeg"] - a["angle_mdeg"] for a, b in zip(first, rows, strict=True)
            ],
            matching_states=[
                a["state_sha256"] == b["state_sha256"] for a, b in zip(first, rows, strict=True)
            ],
        )
    return dict(
        version="angle-guard-1",
        original=seal,
        limit_mdeg=LIMIT_MDEG,
        script=c.digest(Path(__file__)),
        audit=c.digest(Path(audit.__file__)),
        lighter=lighter,
        solver=c.header(light.LIBRARY),
        cycles=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=c.stationary.SHARED)
    p.add_argument("--lighter", action="store_true")
    p.add_argument("--seal", required=True)
    m = p.add_mutually_exclusive_group(required=True)
    for op in ("record", "verify", "check"):
        m.add_argument("--" + op, type=Path)
    a = p.parse_args()
    if a.record and a.record.exists():
        p.error("Choose a fresh output")
    prior = json.loads(a.check.read_bytes()) if a.check else None
    doc = result(a.library, a.lighter, a.seal, prior)
    if a.record:
        c.save(a.record, (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())
    else:
        old = prior if a.check else json.loads(a.verify.read_bytes())
        if c.f.c.encode(old) != c.f.c.encode(doc):
            raise ValueError("Changed guard measurements")
    print("complete", len(doc["cycles"]))


if __name__ == "__main__":
    main()
