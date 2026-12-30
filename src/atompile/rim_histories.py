"""Read the pulse histories and scalar path samples in AtomPile Rim Histories.

The initial push links A to B. Every branch begins at B. Both geometry
paths run from A to B. They are constrained probes, not trajectories.
"""

from __future__ import annotations

import json
from collections import Counter

from . import guide, tables
from . import rim_reversal as pulses
from . import rim_signals as signals
from . import shape_change as paths
from .shim_results import rows
from .snapshot import Snapshot

DIRECTORY = tables.DEFAULT / "rim-histories"
ORIGINAL = "4484e7d4b6ca0cf3ebbe507b624c02497935391a7d28d6b75c487048b0aa32b7"
N = 17
LENGTH = paths.COUNT + 1
PHASES = ("origin", "pulse", *paths.PATHS)
ORIGIN = ("A", "push", "B")
BRANCHES = tuple(pulses.schedule("0.500"))


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("rim-histories", {}).get("manifest")
    if not signals.warm_rim.valid_hex(sha256):
        raise ValueError("Need a trusted Rim Histories manifest")
    db = Snapshot(root, sha256=sha256)
    counts = db.counts
    states = counts.get("states", {})
    points = states.get("bent", 0)
    if (
        set(counts)
        != {"trials", "rules", "rotors", "pulses", "states"} | ({"samples"} if points else set())
        or set(counts["pulses"]) != {"branches"}
        or counts["trials"] != {"histories": N}
        or counts["rules"] != {"settings": 1}
        or counts["rotors"] != {"geometry": 6}
        or not N * 4 + 5 <= counts["pulses"]["branches"] <= 231
        or states.get("origin") != N * 3
        or not 0 <= states.get("pulse", 0) <= counts["pulses"]["branches"]
        or set(states) - set(PHASES)
        or states.get("straight", 0) != points
        or not 0 <= points <= N * LENGTH
        or points % LENGTH
        or counts.get("samples", {}) != ({k: points for k in paths.PATHS} if points else {})
    ):
        raise ValueError("Unexpected history inventory")
    return db


def protocol(db):
    (data,) = rows(db, "rules", "settings")
    if data["source"] != ORIGINAL:
        raise ValueError("Wrong preparation data")
    limits = json.loads(data["limits_json"])
    plan = json.loads(data["plan_json"])
    selected = {
        name + "." + tag: out
        for (name, tag), out in pulses.select(json.loads(data["recovery_json"])).items()
    }
    if set(selected) != set(plan["trials"]) or len(selected) != N:
        raise ValueError("Incomplete starting population")
    return limits, plan["trials"], selected


def origin(item, limits):
    history = item["history"]
    name, site, magnitude = history.rsplit(".", 2)
    study, gear = name.split(".", 1)
    step = site + "." + magnitude
    pulses.schedule(step)
    header = json.loads(item["header_json"])
    data = json.loads(item["origin_json"])
    if (
        study not in pulses.r.PATHS
        or (item["study"], item["gear"], item["step"]) != (study, gear, step)
        or (item["sector"], item["torque_pN_nm"]) != (int(site), int(magnitude))
        or (header["sector"], header["torque"]) != (int(site), int(magnitude))
        or set(data) != set(ORIGIN)
        or any(data[k]["failure"] is not None for k in ORIGIN)
        or any(
            data[k]["record"]["nominal_pN_nm"] != v
            for k, v in zip(ORIGIN, (0, int(magnitude), 0), strict=True)
        )
        or any(
            data[k]["record"]["state_sha256"] != item[h]
            for k, h in zip(ORIGIN, ("initial", "trigger", "changed"), strict=True)
        )
    ):
        raise ValueError("Different history or pulse")
    for key, field in (("A", "initial"), ("B", "changed")):
        if (
            item[field] != header[field]
            or data[key]["record"]["energy_eV"] != header["energy_" + key + "_eV"]
        ):
            raise ValueError("Changed initial or released state")
    decision = pulses.r.decision(data["B"], limits)
    if (
        decision["status"] != "resolved"
        or decision["passes"][1]
        or decision["change_eV"] >= -pulses.ENERGY
    ):
        raise ValueError("The positive pulse did not yield a new zero")
    return data, decision


def trials(db):
    limits, plan, selected = protocol(db)
    cursor = Counter()
    seen = set()
    values = []
    for item in rows(db, "trials", "histories"):
        uid = item["history"]
        if uid in seen or uid not in selected or json.loads(item["header_json"]) != plan[uid]:
            raise ValueError("Wrong history or endpoint plan")
        seen.add(uid)
        _, result = origin(item, limits)
        if result != selected[uid]:
            raise ValueError("Changed recovery verdict")
        schedule = pulses.schedule(item["step"])
        if (
            not len(schedule)
            <= item["branch_count"]
            <= sum(len(loads) for j, loads in schedule.values())
            or not 0 <= item["pulse_count"] <= item["branch_count"]
            or (item["stop"] is None) == (item["knots_json"] is None)
        ):
            raise ValueError("Bad branch lengths")
        sizes = dict(
            origin=3,
            branches=item["branch_count"],
            pulse=item["pulse_count"],
            path=LENGTH if item["stop"] is None else 0,
        )
        for label, count in sizes.items():
            if cursor[label] != item["first_" + label]:
                raise ValueError("Misaligned history")
            cursor[label] += count
        values.append(item)
    states = db.counts["states"]
    if (
        seen != set(selected)
        or cursor["branches"] != db.counts["pulses"]["branches"]
        or any(cursor[k] != states.get(k, 0) for k in ("pulse", "origin"))
        or cursor["path"] != states.get("bent", 0)
    ):
        raise ValueError("Incomplete histories")
    if (
        len({t["initial"] for t in values}) != 8
        or len({t["drawing"] for t in values}) != 6
        or len({t["changed"] for t in values}) != N
        or len({t["carbon_sha256"] for t in values}) != 6
        or len({(t["drawing"], t["carbon_sha256"]) for t in values}) != 6
    ):
        raise ValueError("Different drawing identities")
    return values


def subset(db, table, split, item, start, n):
    if n:
        for batch in db.batches(table, split, offset=start, take=n, batch_size=4):
            for row in batch.to_pylist():
                if row["history"] != item["history"] or row["drawing"] != item["drawing"]:
                    raise ValueError("Wrong drawing or history")
                yield row


def pulse_rows(item, arms, limits):
    step = item["step"]
    pulses.grade(step, arms, limits)
    header = json.loads(item["header_json"])
    for name in pulses.schedule(step):
        source = item["changed"]
        for idx, entry in enumerate(arms[name]):
            result = pulses.status(entry, limits)
            obs = entry["record"]
            target = obs["state_sha256"] if obs else None
            rel = entry["relative"]
            if rel is not None:
                for key in ("A", "B"):
                    if (
                        rel["from_" + key + "_eV"]
                        != obs["energy_eV"] - header["energy_" + key + "_eV"]
                    ):
                        raise ValueError("Wrong reference energy")
            yield dict(
                history=item["history"],
                drawing=item["drawing"],
                arm=name,
                index=idx,
                sector=entry["sector"],
                torque_pN_nm=entry["load"],
                start_sha256=source,
                state_sha256=target,
                status=result,
                energy_eV=obs["energy_eV"] if obs else None,
                along=rel["along"] if rel else None,
                off_axis=rel["off_axis"] if rel else None,
            )
            source = target


def branches(db, item, limits=None):
    if limits is None:
        limits = protocol(db)[0]
    records = list(
        subset(db, "pulses", "branches", item, item["first_branches"], item["branch_count"])
    )
    arms = {k: [] for k in pulses.schedule(item["step"])}
    for row in records:
        if row["arm"] not in arms:
            raise ValueError("Unknown arm")
        arms[row["arm"]].append(json.loads(row["record_json"]))
    for saved, calc in zip(records, pulse_rows(item, arms, limits), strict=True):
        if any(saved[k] != v for k, v in calc.items()):
            raise ValueError("Changed pulse summary")
    if sum(r["state_sha256"] is not None for r in records) != item["pulse_count"]:
        raise ValueError("Missing signed states")
    return arms


def knot_checks(records, header):
    if records.get("failure") is not None:
        reason = records["failure"]
        if set(records) != {"failure"} or not isinstance(reason, str) or not reason:
            raise ValueError("Invalid interrupted path")
        return dict(resolved=False, changes_eV=None, paths=None, stop=reason)
    knots = records["knots"]
    curves = records["curves"]
    if set(knots) != {str(k) for k in range(1, paths.INTERVALS)}:
        raise ValueError("Missing knot")
    verdict = paths.compare(curves, header["torque"])
    for label, note in knots.items():
        point = curves["bent"][paths.SUBDIVISIONS * int(label)]
        if (
            any(not 0 <= note[k] <= 2e-6 for k in ("energy_error_eV", "force_error_eV_A"))
            or not abs(note["solver"]["refine"]["residual_eV_A"] - point["tangential_eV_A"]) <= 2e-6
        ):
            raise ValueError("Inconsistent knot")
    for i, name in [(0, "A"), (-1, "B")]:
        if not abs(curves["straight"][i]["energy_eV"] - header[f"energy_{name}_eV"]) <= 2e-6:
            raise ValueError("Different path endpoints")
    return dict(**verdict, stop=None)


def sample_rows(item, curve):
    work = paths.work(curve, item["torque_pN_nm"])
    for i, p in enumerate(curve):
        yield dict(
            history=item["history"],
            drawing=item["drawing"],
            index=i,
            state_sha256=p["state_sha256"],
            **{
                k: p[k]
                for k in (
                    "energy_eV",
                    "progress",
                    "maximum_A",
                    "off_axis",
                    "tangential_eV_A",
                    "constraint_eV_A",
                )
            },
            **{k + "_eV": work[k][i] for k in paths.WORK},
        )


def curves(db, item):
    if item["stop"] is not None:
        return {"failure": item["stop"]}
    out = {}
    for label in paths.PATHS:
        records = list(subset(db, "samples", label, item, item["first_path"], LENGTH))
        out[label] = series = [json.loads(row["record_json"]) for row in records]
        for actual, expected in zip(records, sample_rows(item, series), strict=True):
            if any(actual[k] != v for k, v in expected.items()):
                raise ValueError("Changed path or applied work")
    return dict(knots=json.loads(item["knots_json"]), curves=out)


def score(db):
    """Reconstruct both reports from the scalar tables, with no force engine."""
    limits, headers, _ = protocol(db)
    trials_out, comparisons = {}, {}
    for item in trials(db):
        uid = item["history"]
        grade = pulses.grade(item["step"], branches(db, item, limits), limits)
        trials_out[uid] = dict(
            step=item["step"], initial=item["initial"], changed=item["changed"], **grade
        )
        comparisons[uid] = knot_checks(curves(db, item), headers[uid])
    return dict(
        pulses=dict(counts=pulses.totals(trials_out), trials=trials_out),
        paths=dict(counts=paths.totals(comparisons), histories=comparisons),
    )
