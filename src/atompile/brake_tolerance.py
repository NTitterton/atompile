"""Eight fixed equal-mass wheels on the same five brake settings.

One start is an opening, a motor and an initial condition. Bit i in
a coverage value belongs to the i-th nominal brake, never a new start.
"""

from __future__ import annotations

import json
from collections import Counter

from . import brake_replay as audit
from . import cold_loads as cold
from . import five_brakes as gear
from . import load_tables as joined

d, loads = gear.d, cold.loads
NAME = "brake-tolerance"
DIRECTORY = joined.root(NAME)
PLANS = {
    "limits": "rules-cut-loads",
    "cold": "rules-cold-loads",
    "service": "rules-five-loads",
    "recipe": "tooth-recipe",
    "history": "tooth-motion",
    "previous": "motion-trials",
    "nominal": "cut-finals",
    "fresh": "cold-ring",
    "primary": "cut-loads",
    "second": "cold-loads",
}
PINS = {
    "limits": "27f7225b2f3b30504bf4b575692a5f533ec477ab06c2159ca595da02d8181f55",
    "cold": "bb075f29e79d341fca742e7d939d7adc408eff80895b3e97243b34f3dfc27206",
    "service": "86b167865f25ca2d06ca787eac56a0ff659bea396195b2cd57f7ce97497a4ed4",
    "recipe": "459ea1f4ce91238e63c66e24e1d3de9f46efc355d7fee7361b5bb1740169f395",
    "history": "8743ee007f2768696f2f1f7386367be680f76a664072063df3f435377c75540f",
    "previous": "5b1bb339b6f2e11aa3f458129328814f7bb9d31dee066c8664e421475ccf8a9c",
    "nominal": "a3233acda6f99dc9d5ee262e5a043568225ef0b8ce2c06c8c81e685f6f4cc8e6",
    "fresh": "e019ed5724b5422143aa63cffdc74da824110cfa5f3f3ab5fbdb66003e29354c",
    "primary": "6b663267c927019f574429c6e4e3c7cce6d680012733a4cf0343688fe97a9094",
    "second": "27bc2871c81803af0228690db42b66cfee1cdef728b65aa63d735a60494b3286",
}
RAW = tuple(PLANS)[4:]
NAMES = {
    "uniform": cold.UNIFORM,
    "irregular": "2121011122020131",
    "previous": cold.PRIOR,
    "singles": "3322111000220231",
    "random": "2020011220100031",
    "unfiltered": "3322111133101233",
    "cold": cold.COLD,
    "equal": cold.EQUAL,
}
ROLES = {v: k for k, v in NAMES.items()}
LEVELS = tuple(float(v) for v in loads.LOADS)
COUNT = dict(
    rotors=dict(geometry=2),
    cuts=dict(geometry=1),
    wheels=dict(geometry=8),
    starts=dict(settings=128),
    launches=dict(measured=10240),
    coverage=dict(results=1024),
    plans=dict(settings=len(PLANS)),
)
ALLOWED = (5.0, 1.25)


def evidence(root=DIRECTORY, *, sha256=None):
    return joined.snapshot(root, NAME, sha256, COUNT, {})


def geometry(db):
    """Return a local coordinate builder for the original S8 and the cut H16."""
    return gear.geometry(db)


def require(docs, pins):
    if tuple(docs) != tuple(PLANS) or pins != PINS:
        raise ValueError("Unexpected brake comparison documents")
    if (
        tuple(float(p[:-2]) for p in loads.PANELS) != ALLOWED
        or tuple(docs["service"]["loads_pN_nm"]) != LEVELS
    ):
        raise ValueError("Unexpected sampling grid")
    if docs["service"]["supply_cap_eV"] != 80:
        raise ValueError("Changed energy ceiling")
    a, b = docs["primary"], docs["second"]
    audit.expect(
        a,
        nominal=pins["nominal"],
        rules=loads.PIN,
        previous=NAMES["irregular"],
        uniform=cold.UNIFORM,
        primary=cold.PRIOR,
    )
    audit.expect(
        b, nominal=pins["fresh"], rules=cold.PIN, control=pins["primary"], primary=cold.COLD
    )
    for name in RAW:
        audit.expect(docs[name], service=pins["service"], kernels=a["kernels"])
    for x, n in ((a, 6), (b, 2)):
        audit.expect(
            x, loads=list(loads.LOADS), recorded=n * 1024, repeated=n * 1024, reused=n * 256
        )
        if sorted(x["drawings"]) != x["names"] or len(x["names"]) != n:
            raise ValueError("Different fleet")
    if set(a["names"] + b["names"]) != set(ROLES) or b["names"] != cold.NAMES:
        raise ValueError("Unknown wheels")
    return a["drawings"] | b["drawings"]


def wheels(lab, drawings):
    for role, w in NAMES.items():
        x = drawings[w]
        audit.geometry(lab, x, w)
        yield dict(
            role=role,
            drawing=w,
            driver=x["driver"],
            follower=x["follower"],
            atoms=x["driver_atoms"] + x["follower_atoms"],
            pair_mDa=x["mass_mDa"],
            period=x["period"],
            moment_Da_A2=x["moment_Da_A2"],
        )


def parts(docs):
    """Expected group keys by source, retaining the original order."""
    for name, roster, follow in (
        ("primary", docs["primary"]["names"], loads.groups(docs["primary"]["names"])),
        ("second", docs["second"]["names"], cold.groups()),
    ):
        base = [(*q, loads.MID) for q in loads.old.cases(roster)]
        yield name, base, follow


def labels(group, drawings, spec):
    """Convert each launch to common units, retaining every original observation."""
    word = group["key"][2]
    rows = audit.launches(group, drawings[word], spec)
    for item, rec in zip(rows, group["records"], strict=True):
        raw = rec["result"]
        fail = raw["failures" if rec["drive"] == "torque" else "failed"]
        limit = item["supply_eV"] is not None and item["supply_eV"] > spec["supply_cap_eV"]
        if item["passed"] != (raw["status"] == "completed" and not fail and not limit):
            raise ValueError("Judge and original limits disagree")
        yield dict(
            **item,
            role=ROLES[word],
            over_budget=limit,
            failures=list(fail),
            steps=raw["steps"],
            clearance=raw.get("min_r_over_sigma"),
            peak_support_nN=raw.get("peak_reaction_nn"),
            late_speed=raw.get("late_throughput"),
            elapsed_ps=raw.get("elapsed_ps"),
        )


def coverage(bands):
    for role, w in NAMES.items():
        for i, start in enumerate(loads.CODE):
            a, b = (
                sum(1 << k for k, level in enumerate(bands[w]) if level[p][start]["ok"])
                for p in loads.PANELS
            )
            yield dict(
                role=role,
                drawing=w,
                start=i,
                opening=start[0],
                drive=start[1],
                condition=start[2],
                at_5fs=a,
                at_1p25fs=b,
                together=a & b,
                nominal=bool(a & b & 4),
                all_five=a & b == 31,
                split_count=(a ^ b).bit_count(),
            )


def flights(db, role=None, *, brake=None, step=None, start=None):
    """Read a subset. Rows at one load contain both passes and misses."""
    if (
        role is not None
        and (type(role) is not str or role not in NAMES)
        or brake is not None
        and (type(brake) not in (int, float) or brake not in LEVELS)
        or step is not None
        and (type(step) not in (int, float) or step not in ALLOWED)
        or start is not None
        and (type(start) is not int or not 0 <= start < 128)
    ):
        raise ValueError("Unknown trial")
    for row in joined.rows(db, "launches", "measured"):
        if (
            (role is None or role == row["role"])
            and (brake is None or row["brake_pN_nm"] == brake)
            and (step is None or row["step_fs"] == step)
            and (start is None or start == row["start"])
        ):
            yield row


def contrast(db, a, b, brakes=LEVELS):
    """Compare exactly the same set of poses under a nonempty subset of settings."""
    if (
        a not in NAMES
        or b not in NAMES
        or a == b
        or not isinstance(brakes, (list, tuple))
        or not brakes
        or any(type(v) not in (int, float) or v not in LEVELS for v in brakes)
        or len(set(brakes)) != len(brakes)
    ):
        raise ValueError("Choose two different wheels and distinct brake settings")
    bits = sum(1 << LEVELS.index(v) for v in brakes)
    passed = {k: set() for k in (a, b)}
    for row in joined.rows(db, "coverage", "results"):
        k = row["role"]
        if k in passed and row["together"] & bits == bits:
            passed[k].add(row["start"])
    x, y = passed[a], passed[b]
    return dict(
        before=len(x), after=len(y), common=sorted(x & y), gains=sorted(y - x), losses=sorted(x - y)
    )


def streams(groups, docs, drawings):
    """Verify reused, new and matched outcomes, keeping all failures."""
    it = iter(groups)
    bands = {}
    for name, base, follow in parts(docs):
        parts_in = []
        for keys in (base, follow):
            block = []
            for key in keys:
                row = next(it, None)
                if not row or row["key"] != list(key):
                    raise ValueError("Changed order or an absent launch group")
                block.append(row)
            parts_in.append(block)
        nominal, measured = parts_in
        ref = docs[name]
        fleet = {k: drawings[k] for k in ref["names"]}
        steps = sum(rec["result"]["steps"] for g in measured for rec in g["records"])
        audit.expect(ref, inputs=d.stamp(nominal), payload=d.stamp(measured), steps=steps)
        if name == "primary":
            here = loads.join(fleet, docs["service"], nominal, measured)
            audit.expect(ref, **loads.report(here, ref["proposals"]))
        else:
            here = cold.join(fleet, docs["service"], nominal, measured)
            controls = {k: bands[k] for k in (cold.UNIFORM, cold.PRIOR)}
            audit.expect(ref, **cold.grade(controls, here))
        bands.update(here)
    if next(it, None) is not None:
        raise ValueError("Extra groups")
    return bands


def rebuild(items, docs, drawings):
    it = iter(items)
    for _, reused, fresh in parts(docs):
        for key in (*reused, *fresh):
            rows = [next(it, None) for _ in range(8)]
            if any(x is None for x in rows):
                raise ValueError("Expected eight launches in each group")
            raw = dict(
                key=list(key),
                records=[
                    dict(drive=r["drive"], start=r["condition"], result=json.loads(r["record"]))
                    for r in rows
                ],
            )
            if d.encode(rows) != d.encode(list(labels(raw, drawings, docs["service"]))):
                raise ValueError("Stored launch and raw record differ")
            yield raw
    if next(it, None) is not None:
        raise ValueError("Extra launches")


def verify_table(db, kind, part, source):
    for a, b in zip(joined.rows(db, kind, part), source, strict=True):
        if d.encode(a) != d.encode(b):
            raise ValueError("Different " + kind)


def summary(docs):
    table = docs["primary"]["scores"] | docs["second"]["scores"]
    return {
        k: dict(
            nominal=table[w]["nominal"],
            robust=table[w]["robust"],
            levels=table[w]["counts"],
            masks=table[w]["load_masks"],
            shared=table[w]["masked"],
        )
        for k, w in NAMES.items()
    }


def replay(db):
    docs, h = joined.documents(db, PLANS)
    drawings = require(docs, h)
    lab = geometry(db)
    lab.verify()
    verify_table(db, "wheels", "geometry", wheels(lab, drawings))
    verify_table(db, "starts", "settings", gear.starts())
    counts = Counter()
    reasons = Counter()
    steps = 0

    def observe():
        nonlocal steps
        for r in flights(db):
            counts[r["status"]] += 1
            counts["passed"] += r["passed"]
            counts["over_budget"] += r["over_budget"]
            reasons.update(r["failures"])
            steps += r["steps"]
            yield r

    bands = streams(rebuild(observe(), docs, drawings), docs, drawings)
    answers = list(coverage(bands))
    verify_table(db, "coverage", "results", answers)
    brief = summary(docs)
    for k in NAMES:
        rows = [v for v in answers if v["role"] == k]
        masks = [sum(1 << r["start"] for r in rows if r["together"] >> i & 1) for i in range(5)]
        full = sum(1 << r["start"] for r in rows if r["all_five"])
        audit.expect(
            brief[k],
            nominal=masks[2].bit_count(),
            robust=full.bit_count(),
            masks=[f"{m:032x}" for m in masks],
            levels=[m.bit_count() for m in masks],
            shared=f"{full:032x}",
        )
    return dict(
        wheels=len(bands),
        launches=10240,
        steps=steps,
        status=dict(counts),
        failures=dict(reasons),
        split=sum(r["split_count"] for r in answers),
        results=brief,
    )
