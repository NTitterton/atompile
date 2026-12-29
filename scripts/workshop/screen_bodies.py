"""Measure a carbon spring proxy on existing H16 shapes, then use it for selection.

No atomistic outcomes from the new designs enter the search. Use --pilot on
its own for the three controls whose response to AIREBO is known already.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from nanollm.workshop import body_cuts as c
from nanollm.workshop import body_response as v

SEARCH = Path("reports/body-search.json")
DRAWINGS = "050e72ed3d8c20e2fa64ad77db7eec32d9c5752c01a9659b5300807b2693f1bc"
PREVIOUS = Path("reports/body-settled.json")
KNOWN = "cdc9c56a5f5e1901291b1fbfad492d976cc8542845c987b0e7417b4e9b24202a"
WEIGHTS = (0.1, v.WEIGHT, 0.5)
LABELS = ("reference", "ring", "selected")
STEP = 512


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path, pin):
    data = path.read_bytes()
    if digest(data) != pin:
        raise ValueError(f"Unexpected input {path.name}")
    return json.loads(data)


def sources():
    return {
        p.name: digest(p.read_bytes()) for p in (Path(__file__), Path(c.__file__), Path(v.__file__))
    }


def sensitivity(rotor):
    return {str(k): v.screen(rotor, k) for k in WEIGHTS}


def control():
    baseline = read(SEARCH, DRAWINGS)
    previous = read(PREVIOUS, KNOWN)
    results = {}
    for key in LABELS:
        _, part = c.recover(baseline, key)
        rows = previous["results"][key]["stiffness"]
        if not all(r["valid"] for r in rows) or [r["half_width_deg"] for r in rows] != [0.1, 0.2]:
            raise ValueError("Missing reference")
        results[key] = dict(
            conductance=baseline[key]["conductance"],
            measured=[r["torque_eV_per_rad2"] for r in rows],
            proxy=sensitivity(part),
        )
    return dict(
        version="body-proxy-v1",
        search=DRAWINGS,
        refinement=KNOWN,
        sources=sources(),
        weight=v.WEIGHT,
        results=results,
    )


def ordering(r):
    return (-r["proxy"]["score_A2"], r["pair_mDa"], r["id"])


def leaders(trace):
    return sorted([r for r in trace if "proxy" in r], key=ordering)


def score(row, part):
    try:
        row["proxy"] = v.screen(part)
    except ValueError as err:
        row["proxy_error"] = str(err)


def project(slots):
    return [c.Slot(*slot) for slot in slots]


def describe(row, driver, body):
    ids = body.project(project(row["slots"]))
    cut = body.build(ids)
    props = c.describe(driver, cut.part)
    probes = sensitivity(cut.part)
    if (
        row["carbon_sha256"] != c.stamp(ids)
        or row["pair_mDa"] != props["pair_mDa"]
        or row["proxy"] != probes[str(v.WEIGHT)]
    ):
        raise ValueError("Drawing did not reproduce")
    checks = {k: round(w, 8) if type(w) is float else w for k, w in cut.checks.items()}
    return dict(
        row,
        **props,
        checks=checks,
        removed_sites=len(cut.removed),
        new_caps=len(cut.caps),
        sensitivity=probes,
    )


def count(rows):
    return dict(
        proposals=len(rows),
        geometry=dict(sorted(Counter(x["result"] for x in rows).items())),
        scored=sum("proxy" in x for x in rows),
        failed=dict(sorted(Counter(x["proxy_error"] for x in rows if "proxy_error" in x).items())),
    )


def adaptive(driver, body, budget, base, start, mutate):
    """New search from the circular grid alone. Never inherit an older branch."""
    rng = random.Random(c.SEED)
    seen = {r["carbon_sha256"] for r in base if "carbon_sha256" in r}
    keep = leaders(base)
    trace = []
    for i in range(start, start + len(base)):
        if (i - start) % 64 == 0:
            print("branch", i, flush=True)
        parent = rng.choice(keep[:12])
        slots = mutate(tuple(project(parent["slots"])), rng)
        row = dict(id=i, parent=parent["id"], slots=[s.code() for s in slots])
        trace.append(row)
        try:
            ids = body.project(slots)
            key = c.stamp(ids)
            row["carbon_sha256"] = key
            if key in seen:
                raise c.Rejected("duplicate")
            seen.add(key)
            cut = body.build(ids)
            total = c.mass(driver.atoms) + c.mass(cut.part.atoms)
            row["pair_mDa"] = total
            if not c.eligible(total, budget):
                raise c.Rejected("over mass")
        except c.Rejected as err:
            row["result"] = str(err)
            continue
        row["result"] = "eligible"
        row["conductance"] = c.measure(cut.part, False)["conductance"]
        score(row, cut.part)
        if "proxy" in row:
            keep.append(row)
            keep.sort(key=ordering)
    return trace


def verify_trace(report, trace):
    """Check eligibility, choices, separation of branches and the proposal budget."""
    if report["history_sha256"] != digest(c.encode(trace)) or len(trace) != 5 * STEP:
        raise ValueError("Different proposal history")
    old = [
        {k: v for k, v in d.items() if k not in ("proxy", "proxy_error")} for d in trace[: 3 * STEP]
    ]
    known = read(SEARCH, DRAWINGS)
    if digest(c.encode(old)) != known["history_sha256"]:
        raise ValueError("Original trace changed")
    for i, row in enumerate(trace):
        if i != row["id"] or (row["result"] == "eligible") != (
            int("proxy" in row) + int("proxy_error" in row)
        ):
            raise ValueError("Invalid response record")
        if row["result"] == "eligible" and not c.eligible(
            row["pair_mDa"], known["reference"]["pair_mDa"]
        ):
            raise ValueError("Over budget")
    base = trace[:STEP]
    for j, label in enumerate(("grid", "old_varied", "old_regular", "varied", "regular")):
        branch = trace[j * STEP : (j + 1) * STEP]
        if report["counts"][label] != count(branch):
            raise ValueError("Changed count")
        rows = base + branch if j else base
        if j >= 3:
            keep = leaders(base)
            seen = {r["carbon_sha256"] for r in base if "carbon_sha256" in r}
            rng = random.Random(c.SEED)
            for row in branch:
                p = rng.choice(keep[:12])
                propose = c.mutate if j == 3 else c.mutate_ring
                expected = propose(tuple(project(p["slots"])), rng)
                if p["id"] != row["parent"] or row["slots"] != [s.code() for s in expected]:
                    raise ValueError("Different proposal")
                if "carbon_sha256" in row:
                    key = row["carbon_sha256"]
                    if (key in seen) != (row["result"] == "duplicate"):
                        raise ValueError("Different deduplication")
                    seen.add(key)
                if "proxy" in row:
                    keep.append(row)
                    keep.sort(key=ordering)
        best = leaders(rows)[0]
        target = report["reranked"][label] if j < 3 else report["selected" if j == 3 else "ring"]
        if not all(target.get(k) == v for k, v in best.items()):
            raise ValueError("Wrong winner")


def search():
    previous = read(SEARCH, DRAWINGS)
    matched, trace = c.generation()
    if previous != matched or len(trace) != 3 * STEP or previous["starts"] != STEP:
        raise ValueError("Different original search")
    driver, body = c.stock()
    for i, row in enumerate(trace):
        if i % 128 == 0:
            print("existing", i, flush=True)
        if row["result"] != "eligible":
            continue
        ids = body.project(project(row["slots"]))
        if c.stamp(ids) != row["carbon_sha256"]:
            raise ValueError("Different carbon sites")
        score(row, body.build(ids).part)
    base = trace[:STEP]
    if not leaders(base):
        raise ValueError("No valid starting geometry")
    budget = previous["reference"]["pair_mDa"]
    counts = {"grid": count(base)}
    reranked = {"grid": leaders(base)[0]}
    for j, name in enumerate(("old_varied", "old_regular"), 1):
        rows = trace[j * STEP : (j + 1) * STEP]
        counts[name] = count(rows)
        reranked[name] = leaders(base + rows)[0]
    winners = {}
    for label, key, f in (("varied", "selected", c.mutate), ("regular", "ring", c.mutate_ring)):
        rows = adaptive(driver, body, budget, base, len(trace), f)
        counts[label] = count(rows)
        trace.extend(rows)
        winners[key] = describe(leaders(base + rows)[0], driver, body)
    report = dict(
        version="body-screen-v1",
        prior=DRAWINGS,
        sources=sources(),
        weight=v.WEIGHT,
        reference=previous["reference"],
        percentage_cap=previous["percentage_cap"],
        seed=c.SEED,
        starts=STEP,
        mutations=STEP,
        parents=12,
        counts=counts,
        reranked=reranked,
        history_sha256=digest(c.encode(trace)),
        **winners,
    )
    verify_trace(report, trace)
    for key in LABELS:
        c.recover(report, key)
    return report, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    out = p.add_mutually_exclusive_group(required=True)
    out.add_argument("--verify", type=Path)
    out.add_argument("--record", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--history", type=Path)
    a = p.parse_args()
    if bool(a.history) == a.pilot:
        p.error("Only a full search needs --history")
    if a.record and (
        a.record.exists() or (a.history and (a.history.exists() or a.history == a.record))
    ):
        p.error("Choose new output paths")
    if a.pilot:
        result = control()
    else:
        result, trace = search()
        raw = c.encode(trace)
        if a.verify:
            with gzip.open(a.history, "rb") as f:
                if f.read(len(raw) + 1) != raw:
                    raise ValueError("Changed history")
        else:
            with a.history.open("xb") as f:
                f.write(gzip.compress(raw, mtime=0))
    if a.verify and c.encode(result) != c.encode(json.loads(a.verify.read_bytes())):
        raise ValueError("Different scores")
    if a.record:
        with a.record.open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")
    print(result["version"], "verified" if a.verify else "recorded")


if __name__ == "__main__":
    main()
