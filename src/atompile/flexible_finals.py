"""Matched static torque errors on the selected gear rims, including missing poses."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import brake_design as d
from . import mesh_results as mesh
from .fetch import digest

SPEC = Path("configs/flexible-finals.json")
PIN = "28564f90b28e6580b4fab522074920d2da00751db4702fdc705475f601c615ae"
PLAN = Path("reports/flexible-finals-plan.json")
REPORT = Path("reports/flexible-finals.json")
RAW = d.archive(REPORT)
BASE = Path("configs/loaded-mesh.json")
OLD = Path("reports/mesh-plan.json")
CONTROL = Path("reports/mesh-contact.json")
PROOF = Path("reports/mesh-audit.json")
UNIFORM = "0" * 16
INDEXED = "3010100233132320"
REFERENCES = (UNIFORM, INDEXED)
SITES = 13880
PHASES = tuple(16 * p + (5 * p) % 8 + half for p in range(16) for half in (0, 8))
POSES = tuple((i, s) for i in PHASES for s in (1, -1))
ROLES = ("learned", "search", "league", "local")
LOAD = 925
LIMIT = 12_000_000


def settings(*, check_files=True):
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Changed sample or protocol")
    cfg = json.loads(SPEC.read_bytes())
    if (
        cfg["indices"] != list(PHASES)
        or cfg["signs"] != [1, -1]
        or cfg["load_pN_nm"] != LOAD
        or cfg["atoms"] != SITES
        or (cfg["uniform"], cfg["indexed"]) != REFERENCES
        or tuple(cfg["roles"]["two"] + cfg["roles"]["eight"]) != ROLES
    ):
        raise ValueError("Wrong sample")
    if check_files:
        for path, pin in cfg["sources"].items():
            f = Path(path)
            if f.is_symlink() or digest(f) != pin:
                raise ValueError("Changed reference " + path)
    return cfg


def code(i, s):
    if type(i) is not int or type(s) is not int or (i, s) not in POSES:
        raise ValueError("Unregistered angle or sign")
    return f"{i:03d}-{'p' if s == 1 else 'm'}"


def wheel(w):
    if type(w) is not str or len(w) != 16 or set(w) - set("0123"):
        raise ValueError("Invalid oriented drawing")
    return w


def drawings(roles):
    if set(roles) != set(ROLES) or roles["learned"] is None or roles["search"] is None:
        raise ValueError("Wrong nominees")
    extra = {wheel(w) for w in roles.values() if w is not None}
    return (*REFERENCES, *sorted(extra - set(REFERENCES)))


def nominations(two, eight):
    if set(two) != set(ROLES[:2]) or set(eight) != set(ROLES[2:]):
        raise ValueError("Changed roles")
    roles = {**two, **{n: None if row is None else row["wheel"] for n, row in eight.items()}}
    drawings(roles)
    return roles


def grid(roles):
    for w in drawings(roles):
        for i, sign in POSES:
            yield dict(key=f"{code(i, sign)}-{w}", drawing=w, index=i, sign=sign, turn=i / 16)


def historical(cfg):
    """Check the full reference archive even though only every eighth pose is used on average."""

    def read(path, packed=False):
        return d.read(path, cfg["sources"][str(path)], 24_000_000, packed=packed)

    plan, report, proof = read(OLD), read(CONTROL), read(PROOF)
    tape = d.archive(CONTROL)
    records = read(tape, True)
    if (
        len(records) != 1024
        or report["requests"] != len(records)
        or report["inputs"]["plan"] != proof["plan"]
        or proof["plan"] != cfg["sources"][str(OLD)]
        or proof["record"] != cfg["sources"][str(CONTROL)]
        or report["archive"] != cfg["sources"][str(tape)]
        or d.stamp(records) != report["payload"]
        or proof["state_hash"] != report["states_sha256"]
        or proof["endpoints"] != report["states"]
    ):
        raise ValueError("Inconsistent historical records")
    cells = {}
    states = []
    for j, (case, item) in enumerate(zip(plan["cases"], records, strict=True)):
        i, s, w = j // 4, 1 if j % 4 < 2 else -1, REFERENCES[j % 2]
        key = f"{i:03d}-{'p' if s == 1 else 'm'}-{j % 2}"
        row = item["record"]
        if (
            case["key"] != key
            or item["key"] != key
            or (case["index"], case["sign"], case["drawing"], case["turn"]) != (i, s, w, i / 16)
            or any(row[k] != case[k] for k in ("drawing", "turn", "sign", "rigid"))
            or row["load_pN_nm"] != s * LOAD
            or row["stop"] != item["check"]["stop"]
        ):
            raise ValueError("Mismatched calibration record")
        if row["stop"] is None:
            if not d.fingerprint(row["state"]) or item["check"]["sites"] != SITES:
                raise ValueError("Invalid calibration endpoint")
            states.append([key, row["state"]])
        elif row["state"] is not None:
            raise ValueError("Unexpected stopped state")
        if (i, s) in POSES:
            cells[w, i, s] = item
    if (
        len(states) != report["states"]
        or d.stamp(states) != proof["state_hash"]
        or len(cells) != 128
    ):
        raise ValueError("Incomplete calibration")
    return plan["drawings"], cells


def usable(row, strict=False):
    return row["status"] == "usable" and (not strict or not row["extra_cc"])


def coverage(rows):
    return dict(
        status=dict(Counter(r["status"] for r in rows.values())),
        reasons=dict(Counter(k for r in rows.values() for k in r["reasons"])),
        usable=sum(usable(r) for r in rows.values()),
        without_extra=sum(usable(r, True) for r in rows.values()),
    )


def contrast(left, right, sign=None, *, strict=False):
    """Pair by angle and signed load. The numerator and denominator use precisely the same requests."""
    positions = [k for k in POSES if sign is None or k[1] == sign]
    if not positions:
        raise ValueError("Unknown direction")

    def take(rows):
        return {k for k in positions if usable(rows[k], strict)}

    a, b = take(left), take(right)
    both = [k for k in positions if k in a & b]

    def keys(group):
        return [code(*k) for k in positions if k in group]

    pairs = [((left[k], right[k]), k[1] * LOAD / 2) for k in both]

    def level(which):
        result = mesh.compare(pairs, which)
        if result is not None:
            result["candidate"] = result.pop("indexed")
        return result

    return dict(
        total=len(positions),
        complete=len(both) == len(positions),
        uniform=len(a),
        candidate=len(b),
        matched=len(both),
        kept=keys(both),
        gained=keys(b - a),
        lost=keys(a - b),
        rigid=level("rigid"),
        relaxed=level("flex"),
    )


def comparison(left, right):
    return dict(
        overall=contrast(left, right),
        positive=contrast(left, right, 1),
        negative=contrast(left, right, -1),
        without_extra=contrast(left, right, strict=True),
    )


def decision(summary):
    q = summary["overall"]
    return bool(
        summary["positive"]["uniform"]
        and summary["negative"]["uniform"]
        and not q["lost"]
        and q["relaxed"] is not None
        and q["relaxed"]["change_pN_nm"] < 0
    )


def common(by_wheel):
    shared = [k for k in POSES if all(usable(rows[k]) for rows in by_wheel.values())]
    return dict(
        matched=len(shared),
        kept=[code(*k) for k in shared],
        torques={
            w: {
                name: mesh.stats([(rows[k][level], k[1] * LOAD / 2) for k in shared])
                for name, level in (("rigid", "rigid"), ("relaxed", "flex"))
            }
            for w, rows in by_wheel.items()
        },
    )


def grade(roles, rows):
    if set(rows) != set(drawings(roles)) or any(set(row) != set(POSES) for row in rows.values()):
        raise ValueError("Incomplete request table")
    pairs = {w: comparison(rows[UNIFORM], data) for w, data in rows.items()}
    main = pairs[roles["learned"]]
    return dict(
        roles=roles,
        success=decision(main),
        complete=main["overall"]["complete"],
        coverage={w: coverage(data) for w, data in rows.items()},
        matched=pairs,
        common=common(rows),
    )


def join(plan, new, reference):
    """Yield records in the locked order and require one measurement for every new cell."""
    fresh = iter(new)
    roles = plan["roles"]
    for case, expected in zip(plan["cases"], grid(roles), strict=True):
        if d.encode({k: case[k] for k in expected}) != d.encode(expected):
            raise ValueError("Invalid request or traversal order")
        old = reference.get((case["drawing"], case["index"], case["sign"]))
        if case["drawing"] in REFERENCES:
            if old is None or old["key"] != case["source_key"]:
                raise ValueError("Wrong reference request")
            entry = dict(old, key=case["key"])
        else:
            if case["source_key"] is not None or old is not None:
                raise ValueError("Presenting a substitute for a new request")
            entry = next(fresh, None)
        if entry is None or entry["key"] != case["key"]:
            raise ValueError("Missing or shuffled response")
        row, check = entry["record"], entry["check"]
        if (
            any(d.encode(row[k]) != d.encode(case[k]) for k in ("turn", "sign", "drawing", "rigid"))
            or row["load_pN_nm"] != LOAD * case["sign"]
            or check["stop"] != row["stop"]
        ):
            raise ValueError("Mismatched measurement")
        if row["stop"] is None:
            if not d.fingerprint(row["state"]) or check["sites"] != SITES:
                raise ValueError("Changed atom count or endpoint")
        elif row["state"] is not None or check != {"stop": row["stop"]}:
            raise ValueError("Unexpected stopped trial data")
        yield case, entry
    end = object()
    if next(fresh, end) is not end:
        raise ValueError("Extra measurement")


def observations(plan, new, reference, base):
    rows = {w: {} for w in drawings(plan["roles"])}
    states = []
    for c, entry in join(plan, new, reference):
        row = entry["record"]
        key = c["index"], c["sign"]
        result = mesh.classify(base, row, entry["check"])
        if result["status"] == "usable":
            mesh.delta(result["rigid"], result["flex"])
        if row["stop"] is None:
            states.append([c["key"], row["state"]])
        rows[c["drawing"]][key] = result
    return rows, states


def summarize(plan, new, reference, base):
    rows, states = observations(plan, new, reference, base)
    return dict(
        endpoints=len(states),
        states_sha256=d.stamp(states),
        atom_records=len(states) * SITES,
        requests=len(plan["cases"]),
        reused=len(reference),
        new=len(new),
        results=grade(plan["roles"], rows),
    )
