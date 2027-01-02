"""Paired torque comparisons from two independently prepared followers at one seat."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import mesh_results as judge
from . import mesh_state as ms
from . import released_shapes as shapes
from .fetch import digest

d, h = shapes.d, shapes.h
CFG = Path("configs/reloaded-rims.json")
PIN = "dfd08a57563b5a8ec4d32c87a6960c4425d2473a3f92853a948de9fe6a69e6c5"
RULES = Path("configs/loaded-mesh.json")
STARTS = Path("reports/reload-starts.json")
REPORT = Path("reports/reloaded-rims.json")
RAW = d.archive(REPORT)
ARMS = ("isolated", "released")
SIZE = 4_000_000
SITES = 13880


def protocol():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed starting state comparison")
    cfg = json.loads(CFG.read_bytes())
    for name, sha in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != sha:
            raise ValueError("Different input " + name)
    rules = json.loads(RULES.read_bytes())
    if (
        tuple(cfg["arms"]) != ARMS
        or cfg["load_pN_nm"] != -rules["load_pN_nm"]
        or cfg["reaction_threshold_pN_nm"] != 2 * rules["limits"]["difference_pN_nm"]
        or cfg["held_shapes"] != shapes.PRIOR
    ):
        raise ValueError("Inconsistent arms, loads or thresholds")
    return cfg, rules


@dataclass(frozen=True)
class Prepared:
    details: dict
    drawing: h.mesh.Assembly
    assembly: h.mesh.Assembly


def change(body, positions):
    xyz = np.ascontiguousarray(positions, dtype=np.float64)
    if (
        xyz.shape != body.x.shape
        or not np.isfinite(xyz).all()
        or not np.array_equal(xyz[body.hub], body.x[body.hub])
    ):
        raise ValueError("Invalid local coordinates or fixed hub")
    return replace(body, x=xyz)


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def contact(view, lag, load, limits):
    lip = ms.interface(view.z, view.initial, len(view.driver.z), view.axis)
    if lip["reactive"] or lip["gap"] < limits["gap"]:
        raise ValueError("Unsafe initial interface")
    return dict(
        reason=None,
        lag=lag,
        input_pN_nm=lip["input_pN_nm"],
        imbalance_pN_nm=load - lip["output_pN_nm"],
        support_nN=lip["support_nN"],
        gap=lip["gap"],
        nearest_A=lip["nearest_A"],
        pair=lip["pair"],
        reactive=lip["reactive"],
    )


def prepare(row, previous, bodies, driver, case, arm, limits):
    ref = case.trial
    key = row["key"]
    name = row["drawing"]
    if (
        arm not in ARMS
        or key != ref["key"]
        or name != ref["drawing"]
        or name != shapes.drawing(key)
        or row["status"] != "usable"
        or row["load_pN_nm"] != ref["load_pN_nm"]
        or row["load_pN_nm"] != -925
        or row["state_sha256"] != ref["loaded_sha256"]
        or row["turn"] * 16 != ref["index"]
        or ref["status"] not in ("returned", "different")
        or case.released is None
    ):
        raise ValueError("Changed request or missing validated starting state")
    base = bodies[name]
    if any(
        not np.array_equal(getattr(base, k), getattr(case.body, k))
        for k in ("z", "bonds", "hub", "x")
    ):
        raise ValueError("Different original geometry")
    initial = getattr(case, arm)
    source = ref["release_sha256" if arm == "released" else "isolated_sha256"]
    if signature(initial) != source or signature(driver) != previous:
        raise ValueError("Changed isolated state")
    pair = {"S8": change(bodies["S8"], driver[:, :3]), name: change(base, initial[:, :3])}
    drawing = h.mesh.place(bodies, row)
    view = h.mesh.place(pair, row)
    mask = np.r_[view.driver.hub, view.follower.hub]
    if len(mask) != SITES or not np.array_equal(view.initial[mask], drawing.initial[mask]):
        raise ValueError("Misaligned starting supports")
    load = row["load_pN_nm"]
    rigid = contact(view, row["initial_lag"], load, limits)
    info = dict(
        key=key,
        arm=arm,
        history=ref["status"],
        driver_sha256=previous,
        follower_sha256=source,
        original_sha256=ref["loaded_sha256"],
        coordinates_sha256=signature(view.initial),
        drawing=name,
        turn=row["turn"],
        sign=-1,
        load_pN_nm=load,
        rigid=rigid,
    )
    return Prepared(info, drawing, view)


def schedule(held, release, cfg, rules):
    if held.sha256 != cfg["held_shapes"] or release.sha256 != cfg["released_shapes"]:
        raise ValueError("Wrong state archive")
    records = {r["key"]: r for r in h.sequence(held)}
    bodies = h.library(held)
    links = list(shapes.trials(release))
    rotors = {v["id"]: h.body(v) for v in shapes.rows(release, "rotors", "geometry")}
    if set(rotors) != set(bodies) or any(
        not np.array_equal(getattr(bodies["S8"], k), getattr(rotors["S8"], k))
        for k in ("z", "bonds", "hub", "x")
    ):
        raise ValueError("Different S8 driver or drawing inventory")
    original = shapes.lookup(release, "states", "isolated")
    loaded = shapes.lookup(release, "starts", "loaded")
    after = shapes.lookup(release, "states", "released")
    driver = original["S8"]
    previous = driver["state_sha256"]
    rotor = shapes.unpack(bodies["S8"], driver, "S8", previous)
    plan = {}
    for ref in links:
        key = ref["key"]
        name = ref["drawing"]
        case = shapes.observe(ref, rotors[name], original[name], loaded.pop(key), after.pop(key))
        for arm in ARMS:
            plan[key + "-" + arm] = prepare(
                records[key], previous, bodies, rotor, case, arm, rules["limits"]
            )
    if loaded or after or len(plan) != 36:
        raise ValueError("Incomplete starts")
    return plan


def starts(plan):
    if len(plan) != 36:
        raise ValueError("Expected two arms at each of eighteen poses")
    items = {key: item.details for key, item in sorted(plan.items())}
    for key, item in items.items():
        if key != item["key"] + "-" + item["arm"]:
            raise ValueError("Different preparation")
        other = items[item["key"] + "-" + ARMS[0]]
        fields = (
            "key",
            "history",
            "original_sha256",
            "driver_sha256",
            "drawing",
            "turn",
            "sign",
            "load_pN_nm",
        )
        if (
            any(other[k] != item[k] for k in fields)
            or other["rigid"]["lag"] != item["rigid"]["lag"]
        ):
            raise ValueError("Inconsistent matched starts")
    return dict(protocol=PIN, starts=items)


def request(details):
    return {k: details[k] for k in ("turn", "drawing", "rigid", "sign", "load_pN_nm")}


def read_state(view, row, raw):
    """Check coordinate and force blocks in local site order against the original anchors."""
    if raw is None or row["stop"] is not None or row["state"] is None:
        raise ValueError("Missing physical state")
    x = h.gear_states.array(SITES, raw, row["state"])
    if ms.evaluate(view, x[:, :3].copy(), x[:, 3:].copy()) != row["final"]:
        raise ValueError("Different endpoint measurements")
    return x


def grade(start, item, rules):
    rec = item["record"]
    if (
        start != item["start"]
        or any(rec[k] != v for k, v in request(start).items())
        or (rec["stop"] is None) != d.fingerprint(rec["state"])
    ):
        raise ValueError("Inconsistent reload")
    marked = judge.classify(rules, rec, item["check"])
    seen = rec.get("final")
    if (seen is None) != (rec["stop"] is not None):
        raise ValueError("Unexpected final measurement")
    value = marked["flex"]
    return dict(
        status=marked["status"],
        flags=marked["reasons"],
        input_pN_nm=value,
        error_pN_nm=None if value is None else value - rec["load_pN_nm"] / 2,
        lag=rec.get("lag"),
        extra_cc=marked["extra_cc"],
        support_nN=None
        if seen is None
        else max(seen[k]["support_nN"] for k in ("contact", "driver", "follower")),
        gap=None if seen is None else seen["contact"]["gap"],
        state_sha256=rec["state"],
    )


def match(key, history, first, second, threshold):
    usable = first["status"] == "usable", second["status"] == "usable"
    group = {
        (False, False): "neither",
        (True, False): "isolated_only",
        (False, True): "released_only",
        (True, True): "both",
    }[usable]
    delta = second["input_pN_nm"] - first["input_pN_nm"] if all(usable) else None
    if delta is not None and not math.isfinite(delta):
        raise ValueError("Nonfinite paired reaction")
    return dict(
        key=key,
        history=history,
        isolated=first,
        released=second,
        group=group,
        delta_pN_nm=delta,
        absolute_pN_nm=None if delta is None else abs(delta),
        changed=None if delta is None else abs(delta) > threshold,
        strict=all(usable) and first["extra_cc"] is False and second["extra_cc"] is False,
    )


def stats(items):
    matched = [item for item in items if item["group"] == "both"]

    def rms(arm):
        if not matched:
            return None
        return math.sqrt(
            math.fsum(item[arm]["error_pN_nm"] ** 2 for item in matched) / len(matched)
        )

    top = max(matched, key=lambda item: item["absolute_pN_nm"], default=None)
    return dict(
        attempts=len(items),
        coverage={
            group: sum(item["group"] == group for item in items)
            for group in ("both", "isolated_only", "released_only", "neither")
        },
        outcomes={arm: dict(Counter(item[arm]["status"] for item in items)) for arm in ARMS},
        strict=sum(item["strict"] for item in matched),
        rms_pN_nm={arm: rms(arm) for arm in ARMS},
        changed=sum(item["changed"] for item in matched),
        largest_pN_nm=top["absolute_pN_nm"] if top else None,
        largest_key=top["key"] if top else None,
    )


def summarize(start, entries, cfg, rules):
    if start["protocol"] != PIN or len(entries) != 36 or set(entries) != set(start["starts"]):
        raise ValueError("Expected 36 measurements for the registered starts")
    requests = start["starts"]
    keys = sorted({v["key"] for v in requests.values()})
    if len(keys) != 18 or Counter(k[:5] for k in keys) != Counter(dict.fromkeys(shapes.POSES, 6)):
        raise ValueError("Missing signed comparison")
    results = []
    for key in keys:
        arms = []
        for arm in ARMS:
            name = key + "-" + arm
            if name not in requests or requests[name]["arm"] != arm or requests[name]["key"] != key:
                raise ValueError("Wrong arm")
            arms.append(grade(requests[name], entries[name], rules))
        history = requests[key + "-isolated"]["history"]
        if (
            history not in ("returned", "different")
            or history != requests[key + "-released"]["history"]
        ):
            raise ValueError("Inconsistent load history")
        results.append(match(key, history, *arms, cfg["reaction_threshold_pN_nm"]))
    return dict(
        protocol=PIN,
        start_sha256=d.stamp(start),
        payload=d.stamp(entries),
        all=stats(results),
        pose={step: stats([r for r in results if r["key"][:5] == step]) for step in shapes.POSES},
        history={
            label: stats([r for r in results if r["history"] == label])
            for label in ("returned", "different")
        },
        trials=results,
    )
