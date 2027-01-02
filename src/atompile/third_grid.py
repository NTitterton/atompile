"""Third Grid. Do the fixed finalists beat Uniform after completing the 1 fs panel?"""

from __future__ import annotations

import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

from . import brake_steps as earlier
from . import eight_finals as whole
from .fetch import digest

two, d, loads = whole.pair, whole.d, whole.loads
CFG = Path("configs/third-grid.json")
PIN = "a324e665baaa1b6471d52424a5474585109167a4df9401c93d977c0d3921f5c5"
PLAN = Path("reports/third-grid-plan.json")
OUT = Path("reports/third-grid.json")
RAW = d.archive(OUT)
REF = d.REFERENCE
N = 128
STEP = "1fs"
ORDER = (*loads.PANELS, STEP)
ROLES = {
    "learned": ["two", "learned"],
    "search": ["two", "search"],
    "league": ["eight", "league"],
    "local": ["eight", "local"],
}


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed third grid")
    doc = json.loads(CFG.read_bytes())
    if (
        doc["version"] != "third-grid-1"
        or doc["base"] != REF
        or doc["starts"] != N
        or doc["manifest"] != earlier.MANIFEST
        or doc["order"] != list(ORDER)
        or doc["step_ps"] != earlier.STEPS[STEP]
        or doc["roles"] != ROLES
        or doc["loads_pN_nm"] != list(loads.LOADS)
        or doc["old_complete"] != 81
    ):
        raise ValueError("Different starts, roles or comparison")
    for k, v in doc["sources"].items():
        p = Path(k)
        if p.is_symlink() or digest(p) != v:
            raise ValueError("Changed selection or kernel source " + k)
    return doc


def nominations(pair, rim):
    if (
        pair["protocol"] != d.PIN
        or rim["protocol"] != whole.e.PIN
        or pair["reference"] != REF
        or rim["reference"] != REF
        or pair["profiles"][REF] != rim["control_profile"]
        or pair["profiles"][REF]["robust"] != 81
    ):
        raise ValueError("Wrong nominees or reference")
    out = {}
    for name, (source, key) in ROLES.items():
        doc = pair if source == "two" else rim
        item = doc["nominations"][key]
        if item is None:
            if source == "two" or doc["joint"][key] or doc["evaluation"][key] is not None:
                raise ValueError("Missing entry")
            out[name] = None
            continue
        word = item if source == "two" else item["wheel"]
        d.s.number(word)
        if (
            word not in doc["profiles"]
            or doc["joint"][key] is not doc["evaluation"][key]["joint"]["both"]
        ):
            raise ValueError("Unmeasured entry or wrong verdict")
        out[name] = dict(drawing=word, original=doc["joint"][key])
    return out


def roster(roles):
    if set(roles) != set(ROLES):
        raise ValueError("Include all four methods")
    words = sorted({REF} | {item["drawing"] for item in roles.values() if item is not None})
    for w in words:
        d.s.number(w)
    return words


def address(word, i, j, step):
    d.s.number(word)
    if (
        type(i) is not int
        or not 0 <= i < N
        or type(j) is not int
        or j not in loads.STEPS
        or step not in ORDER
    ):
        raise ValueError("Unknown condition")
    opening, motor, start = loads.CODE[i]
    tooth, _, clock = loads.old.indices(opening)
    return word, opening, motor, start, tooth, clock


def jobs(words, prior):
    if not 1 <= len(words) <= 5 or words != sorted(set(words)) or REF not in words:
        raise ValueError("Include the exact reference and each distinct nominee")
    for w in words:
        d.s.number(w)
    full = [(w, i, j, STEP) for i, w, j in product(range(N), words, loads.STEPS)]
    if not set(prior) <= set(full):
        raise ValueError("Unexpected reused launch")
    return [k for k in full if k not in prior]


def reuse(words, rows):
    out = {}
    for item in rows:
        role, i, j, step = item["key"]
        w = earlier.bt.NAMES[role]
        if step != STEP or w not in words:
            continue
        key = (w, i, j, step)
        address(*key)
        if key in out:
            raise ValueError("Repeated prior measurement")
        out[key] = item["result"]
    return out


def trial(key, raw, spec, moment):
    w, opening, drive, start, tooth, clock = address(*key)
    _, i, j, step = key
    cfg = dict(spec, panels=spec["panels"] | {STEP: earlier.STEPS[STEP]})
    if (drive == "torque" or raw["status"] != "unseated") and (
        raw["clock"] != clock
        or raw["span_angstrom"] != cfg["span_A"]
        or raw["axial_angstrom"] != cfg["axial_A"]
    ):
        raise ValueError("Changed mounting")
    rec = dict(key=[step, w, j, tooth, drive, start], result=raw)
    score = loads.g.measure(rec, cfg, moment)
    failures = raw["failures" if drive == "torque" else "failed"]
    if score["ok"] != (not failures and not score["blocked"] and raw["status"] == "completed"):
        raise ValueError("Changed admission")
    if score["ok"] and not math.isclose(
        raw["load_work_ev"],
        score["uniform_eV"] + score["variable_eV"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError("Energy mismatch")
    if loads.CODE[i] != (opening, drive, start):
        raise ValueError("Changed start")
    return dict(
        **score,
        status=raw["status"],
        work_eV=raw["load_work_ev"] if raw["status"] == "completed" else None,
        rejected=failures,
    )


def extended(bands, extra):
    names = sorted(bands)
    if set(jobs(names, {})) != set(extra):
        raise ValueError("Require every launch on the third grid")
    out = {}
    for w, band in bands.items():
        loads.robust(band)
        out[w] = [
            {**panel, STEP: {key: extra[w, i, j, STEP] for i, key in enumerate(loads.CODE)}}
            for j, panel in enumerate(band)
        ]
    return out


def passed(band):
    if len(band) != len(loads.STEPS) or any(
        set(v) != set(ORDER) or any(set(block) != set(loads.CODE) for block in v.values())
        for v in band
    ):
        raise ValueError("Require all five brakes and every start")
    return {s: [{k for k, x in b[s].items() if x["ok"]} for b in band] for s in ORDER}


def history(sets):
    if set(sets) != set(ORDER):
        raise ValueError("Three time steps required")
    return ["".join("1" if key in sets[s] else "0" for s in ORDER) for key in loads.CODE]


def patterns(seq):
    counts = Counter(seq)
    return {f"{n:03b}": counts[f"{n:03b}"] for n in range(8)}


def coverage(sets):
    base = {step: set.intersection(*seq) for step, seq in sets.items()}
    previous = base[ORDER[0]] & base[ORDER[1]]
    full = previous & base[STEP]
    masks = [history({s: v[j] for s, v in sets.items()}) for j in loads.STEPS]
    return (
        dict(
            at_step={s: len(a) for s, a in base.items()},
            earlier=len(previous),
            strict=len(full),
            complete=loads.mask(full),
            start_patterns=patterns(history(base)),
            brake_patterns=patterns([x for row in masks for x in row]),
            per_load=[patterns(row) for row in masks],
            starts_lost=[i for i, k in enumerate(loads.CODE) if k in previous - full],
            by_motor={mode: sum(k[1] == mode for k in full) for mode in loads.old.DRIVES},
            masks={s: [loads.mask(a) for a in sets[s]] for s in ORDER},
        ),
        base,
        full,
    )


def energy(first, second, starts, levels):
    out = {}
    for s in ORDER:
        x = loads.energy(first, starts, s, levels)
        y = loads.energy(second, starts, s, levels)
        changes = {k: y[k] - v for k, v in x.items() if k != "samples"} if x else None
        out[s] = dict(reference=x, candidate=y, changes=changes)
    return out


def compare(original, one, other, old_starts, new_starts):
    x, base, before = old_starts
    y, proposed, after = new_starts
    shared = before & after
    record = energy(one, other, shared, loads.STEPS)
    efficiency = {
        s: item["changes"]["uniform_fraction"] if item["changes"] else None
        for s, item in record.items()
    }
    previous = [{p: panel[p] for p in loads.PANELS} for panel in one]
    replacement = [{p: panel[p] for p in loads.PANELS} for panel in other]
    old = loads.compare(previous, replacement)
    change = {s: len(proposed[s]) - len(base[s]) for s in ORDER}
    check = two.success(old, {s: change[s] for s in loads.PANELS})
    if (
        check["both"] is not original
        or old["previous"] != x["earlier"]
        or old["current"] != y["earlier"]
    ):
        raise ValueError("Original qualification changed")
    verdict = qualify(original, change[STEP], len(after) - len(before), efficiency)
    return dict(
        original=original,
        change_by_step=change,
        change=len(after) - len(before),
        common=len(shared),
        reference=len(before),
        proposed=len(after),
        shared=loads.mask(shared),
        gained=[i for i, k in enumerate(loads.CODE) if k in after - before],
        lost=[i for i, k in enumerate(loads.CODE) if k in before - after],
        efficiency=efficiency,
        work=record,
        by_drive={
            motor: energy(one, other, {k for k in shared if k[1] == motor}, loads.STEPS)
            for motor in loads.old.DRIVES
        },
        by_brake=[energy(one, other, shared, [j]) for j in loads.STEPS],
        qualifies=verdict,
    )


def qualify(original, third, strict, ratios):
    if (
        type(original) is not bool
        or type(third) is not int
        or type(strict) is not int
        or set(ratios) != set(ORDER)
        or any(
            v is not None and (type(v) not in (int, float) or not math.isfinite(v))
            for v in ratios.values()
        )
    ):
        raise ValueError("Incomplete comparison")
    return (
        original
        and third > 0
        and strict > 0
        and all(v is not None and v > 0 for v in ratios.values())
    )


def grade(roles, bands, extra):
    if sorted(bands) != roster(roles):
        raise ValueError("Changed nominee list")
    latest = extended(bands, extra)
    counts = {w: coverage(passed(b)) for w, b in latest.items()}
    if counts[REF][0]["earlier"] != 81:
        raise ValueError("Different reference starts")
    screens = {}
    for k, v in roles.items():
        if v is None:
            screens[k] = None
        else:
            w = v["drawing"]
            screens[k] = compare(v["original"], latest[REF], latest[w], counts[REF], counts[w])
    outcomes = {k: s["qualifies"] if s else None for k, s in screens.items()}
    return dict(
        entries=roles,
        counts={w: items[0] for w, items in counts.items()},
        comparisons=screens,
        qualified=outcomes,
        primary=outcomes["learned"],
    )
