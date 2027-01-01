"""Read direct contact checks for cut pairs, shared gains and disputed brake trials.

The experimental cohorts have different selection rules. Use the launch settings as keys
and keep the cohort labels when aggregating. The 1,980 reference rows already appear in
Brake Tolerance.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from . import brake_steps as steps
from . import opposite_teeth as teeth
from . import shared_gains as gains

bt, d = steps.bt, steps.d
joined, loads = bt.joined, steps.loads
NAME = "contact-checks"
DIRECTORY = joined.root(NAME)
PLANS = {
    **bt.PLANS,
    "move_rules": "rules-opposite-teeth",
    "move_plan": "opposite-teeth-plan",
    "opposite": "opposite-teeth",
    "gain_rules": "rules-shared-gains",
    "gain_plan": "shared-gains-plan",
    "shared": "shared-gains",
    "step_rules": "rules-brake-steps",
    "steps": "brake-steps",
}
FIXED = {
    **bt.PINS,
    "move_rules": teeth.PIN,
    "move_plan": "fead97fba7fbd8884e2ec6da6e147c87d054c90eecbcbdb8c9230d58db88079c",
    "gain_rules": gains.PIN,
    "gain_plan": "3bb3561200990499ba3581ea9a7cc3520d5aeb5b32626aed737fc9feefa79743",
    "step_rules": steps.PIN,
}
FRESH = ("opposite", "shared", "steps")
PARTS = (*FRESH, "reference")
COUNT = {
    "plans": {"settings": len(PLANS)},
    "rotors": {"geometry": 2},
    "cuts": {"geometry": 1},
    "starts": {"settings": 128},
    "wheels": {"geometry": 279},
    "coverage": {"reference": 1024},
    "launches": dict(opposite=5200, shared=2816, steps=1185, reference=1980),
    "matched": dict(opposite=2600, shared=1408, disputed=195, complete=795),
}
NAMES = tuple(COUNT["matched"])


def evidence(root=DIRECTORY, *, sha256=None):
    return joined.snapshot(root, NAME, sha256, COUNT, {})


def geometry(db):
    """Reconstruct S8 and an edited H16 directly from the snapshot."""
    return bt.geometry(db)


def expect(actual, expected):
    if d.encode(actual) != d.encode(expected):
        raise ValueError("Inconsistent contact evidence")


def require(docs, pins):
    if (
        tuple(docs) != tuple(PLANS)
        or set(docs) != set(pins)
        or any(pins[k] != v for k, v in FIXED.items())
    ):
        raise ValueError("Unrecognized motion plan or selection")
    fixed = bt.require({k: docs[k] for k in bt.PLANS}, {k: pins[k] for k in bt.PLANS})
    kernels = docs["primary"]["kernels"]
    bt.audit.expect(
        docs["opposite"],
        rules=teeth.PIN,
        plan=pins["move_plan"],
        kernels=kernels,
        recorded=5200,
        repeated=5200,
    )
    bt.audit.expect(
        docs["shared"], protocol=gains.PIN, plan=pins["gain_plan"], recorded=2816, repeated=2816
    )
    bt.audit.expect(
        docs["steps"],
        rules=steps.PIN,
        archive_reused=steps.MANIFEST,
        kernels=kernels,
        recorded=1185,
        repeated=1185,
    )
    if docs["shared"]["reference"]["kernels"] != kernels or tuple(gains.FINE) != teeth.STEPS:
        raise ValueError("Different engines or step limits")
    return fixed


def families(opposite, shared):
    groups = {
        "opposite": teeth.names(opposite),
        "shared": shared["drawings"],
        "reference": list(bt.NAMES.values()),
    }
    if [len(s) for s in groups.values()] != [260, 11, 8] or len(
        {w for g in groups.values() for w in g}
    ) != 279:
        raise ValueError("Unexpected drawing overlap")
    return groups


def physical(follower, word):
    mass = np.where(follower.numbers == 1, 1.008, 12.011)
    moment = float((mass * (follower.xyz[:, :2] ** 2).sum(1)).sum())
    period = next(k for k in (1, 2, 4, 8, 16) if word[k:] + word[:k] == word)
    return moment, period


def wheels(lab, groups, drawings):
    """Recreate all capped rotors. Check signatures before assigning trial records."""
    if set(drawings) != {w for names in groups.values() for w in names}:
        raise ValueError("Missing local geometry")
    for k, words in groups.items():
        for word in words:
            ref = drawings[word]
            bt.audit.geometry(lab, ref, word)
            if physical(lab.follower(word), word) != (ref["moment_Da_A2"], ref["period"]):
                raise ValueError("Different polar inertia or symmetry")
            yield dict(
                role=bt.ROLES.get(word, k),
                drawing=word,
                driver=ref["driver"],
                follower=ref["follower"],
                atoms=ref["driver_atoms"] + ref["follower_atoms"],
                pair_mDa=ref["mass_mDa"],
                period=ref["period"],
                moment_Da_A2=ref["moment_Da_A2"],
            )


def variant(name, role, index, rating, step, raw, moment, spec, *, nearest=None):
    """Restore launch labels from raw motor measurements with the actual load and step."""
    if (
        type(index) is not int
        or not 0 <= index < 128
        or step not in steps.ORDER
        or type(rating) not in (float, int)
    ):
        raise ValueError("Bad start or resolution")
    if rating not in (*teeth.LOADS, *loads.LOADS):
        raise ValueError("Unknown brake")
    opening, motor, condition = loads.CODE[index]
    tooth, _, clock = loads.old.indices(opening)
    if (motor == "torque" or raw["status"] != "unseated") and (
        raw["clock"] != clock
        or raw["span_angstrom"] != spec["span_A"]
        or raw["axial_angstrom"] != spec["axial_A"]
    ):
        raise ValueError("Changed mounting")
    rig = dict(spec, panels=spec["panels"] | steps.STEPS, loads_pN_nm=[rating])
    result = loads.g.measure(
        dict(key=[step, name, 0, tooth, motor, condition], result=raw), rig, moment
    )
    limit = result["supply_eV"] is not None and result["supply_eV"] > spec["supply_cap_eV"]
    fail = raw["failures" if motor == "torque" else "failed"]
    done = raw["status"] == "completed"
    if result["ok"] is not (done and not fail and not limit):
        raise ValueError("Unexpected launch grade")
    variable = None
    if nearest is not None:
        if set(nearest) != {"minimum", "closest", "variable_tooth"} or nearest[
            "variable_tooth"
        ] not in (*range(16), None):
            raise ValueError("Different closest-approach evidence")
        variable = nearest["variable_tooth"]
        if variable is not None and type(variable) is not int:
            raise ValueError("Invalid tooth number")
    return dict(
        drawing=name,
        role=role,
        start=index,
        opening=opening,
        drive=motor,
        condition=condition,
        step_fs=float(step[:-2]),
        brake_pN_nm=float(rating),
        status=raw["status"],
        passed=result["ok"],
        steps=raw["steps"],
        supply_eV=result["supply_eV"],
        work_eV=raw["load_work_ev"] if done else None,
        uniform_eV=result.get("uniform_eV"),
        torque_pN_nm=result["mean_torque_pN_nm"],
        record=d.encode(raw).decode(),
        over_budget=limit,
        failures=fail,
        clearance=raw.get("min_r_over_sigma"),
        peak_support_nN=raw.get("peak_reaction_nn"),
        late_speed=raw.get("late_throughput"),
        elapsed_ps=raw.get("elapsed_ps"),
        closest_tooth=variable,
        closest_record=None if nearest is None else d.encode(nearest).decode(),
    )


def flights(db, family, *, drawing=None, start=None, step=None, brake=None):
    if (
        family not in PARTS
        or start is not None
        and (type(start) is not int or not 0 <= start < 128)
        or step is not None
        and (type(step) not in (int, float) or step not in (5, 2.5, 1.25, 1))
        or brake is not None
        and (type(brake) not in (int, float) or brake not in (*teeth.LOADS, *loads.LOADS))
    ):
        raise ValueError("Choose a valid family, start, step and brake")
    if drawing is not None:
        bt.gear.tooth_recipe.digits(drawing)
    for r in joined.rows(db, "launches", family):
        if (
            (drawing is None or r["drawing"] == drawing)
            and (start is None or r["start"] == start)
            and (step is None or r["step_fs"] == step)
            and (brake is None or r["brake_pN_nm"] == brake)
        ):
            yield r


def candidates(coverage):
    kept, disputed = steps.grid(coverage)
    return list(sorted(disputed)), [
        (r, i, j) for r in steps.ROLES for i in kept[r] for j in range(5)
    ]


def matched(name, entries):
    """One complete series, ordered from the largest step to the smallest."""
    if name not in NAMES:
        raise ValueError("Unknown comparison")
    expected = {
        "opposite": [5, 1.25],
        "shared": [5, 1.25],
        "disputed": [5, 2.5, 1.25, 1],
        "complete": [5, 1.25, 1],
    }[name]
    if [q["step_fs"] for q in entries] != expected or any(
        type(q["passed"]) is not bool for q in entries
    ):
        raise ValueError("Incomplete step sequence")
    fields = ("role", "drawing", "start", "brake_pN_nm", "opening", "drive", "condition")
    common = {k: entries[0][k] for k in fields}
    for q in entries:
        expect({k: q[k] for k in fields}, common)
    flags = [q["passed"] for q in entries]
    if name == "disputed" and flags[0] == flags[2] or name == "complete" and not all(flags[:2]):
        raise ValueError("Wrong group assignment")
    return dict(
        **common,
        steps_fs=[float(x) for x in expected],
        passes=flags,
        pattern="".join(str(int(x)) for x in flags),
        changes=sum(x != y for x, y in zip(flags[:-1], flags[1:], strict=True)),
        all_pass=all(flags),
        any_pass=any(flags),
    )


def matches(db, group):
    if group not in NAMES:
        raise ValueError("Unknown comparison")
    yield from joined.rows(db, "matched", group)


def schedule(docs, coverage):
    """Generate the canonical order for both conversion and independent replay."""
    names = families(docs["move_plan"], docs["gain_plan"])
    disputed, complete = candidates(coverage)
    order = {k: [] for k in PARTS}
    for word in names["opposite"]:
        for i, j, step in teeth.GRID:
            order["opposite"].append((word, j * 8 + 3, teeth.LOADS[i], step))
    for word, i in gains.keys(docs["gain_plan"]):
        for step in gains.FINE:
            order["shared"].append((word, i, loads.LOADS[2], step))
    for role, i, j, step in steps.jobs(*steps.grid(coverage)):
        order["steps"].append((bt.NAMES[role], i, loads.LOADS[j], step))
    for role, i, j in disputed + complete:
        for step in loads.PANELS:
            order["reference"].append((bt.NAMES[role], i, loads.LOADS[j], step))
    keys = [q for group in order.values() for q in group]
    if len(keys) != len(set(keys)) or {k: len(v) for k, v in order.items()} != COUNT["launches"]:
        raise ValueError("Extra or repeated launch key")
    return order


def groupings(coverage, order, lookup):
    for section in ("opposite", "shared"):
        for i in range(0, len(order[section]), 2):
            key = order[section][i]
            yield section, matched(section, [lookup[*key[:3], s] for s in teeth.STEPS])
    for name, cases in zip(("disputed", "complete"), candidates(coverage), strict=True):
        for r, i, j in cases:
            seq = steps.ORDER if name == "disputed" else ("5fs", "1.25fs", "1fs")
            yield name, matched(name, [lookup[bt.NAMES[r], i, loads.LOADS[j], s] for s in seq])


def raw_item(row):
    raw = json.loads(row["record"])
    meta = row["closest_record"]
    return raw, None if meta is None else json.loads(meta)


def variable_sites(lab):
    """Recover tooth membership by changing one cut at a time, including new hydrogens."""

    def points(word):
        atoms = lab.follower(word)
        keys = {(int(z), *xyz) for z, xyz in zip(atoms.numbers, atoms.xyz, strict=True)}
        if len(keys) != len(atoms.numbers):
            raise ValueError("Coincident stock sites")
        return keys

    shared = points("0" * 16)
    choices = {}
    for tooth in range(16):
        for digit in "123":
            for key in shared ^ points("0" * tooth + digit + "0" * (15 - tooth)):
                if choices.setdefault(key, tooth) != tooth:
                    raise ValueError("Ambiguous variable tooth")
    return choices


def _rotate(xyz, angle):
    c, s = np.cos(angle), np.sin(angle)
    return xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def _check_gap(left, right, a, b, width, ratio):
    # A shorter scaled pair must lie inside this slab, even if both atoms are carbon.
    reach = 3.4 * width * ratio + 1e-9
    u = np.flatnonzero(left[:, 0] >= right[:, 0].min() - reach)
    v = np.flatnonzero(right[:, 0] <= left[:, 0].max() + reach)
    if not len(u) or not len(v):
        raise ValueError("No pair within the measured gap")
    low = np.inf
    for j in range(0, len(u), 64):
        ids = u[j : j + 64]
        delta = left[ids, None, :] - right[None, v, :]
        sigma = (3.4 - 0.375 * ((a[ids, None] == 1).astype(int) + (b[None, v] == 1))) * width
        low = min(low, np.min(np.einsum("ijk,ijk->ij", delta, delta) / sigma**2))
    if not abs(np.sqrt(low) - ratio) < 1e-10:
        raise ValueError("A different pair is closer at this frame")


def contact(driver, follower, sites, row):
    """Check the two sites and every possible closer pair at the saved minimum frame.

    Return the positions in angstrom, or None when the motor never seated.
    A single frame alone cannot show that no earlier or later frame came closer.
    """
    raw, trace = raw_item(row)
    if trace is None:
        raise ValueError("Select a launch with a contact trace")
    reading, near = trace["minimum"], trace["closest"]
    if raw["status"] == "unseated":
        if any(
            x is not None for x in (reading, near, trace["variable_tooth"], row["closest_tooth"])
        ):
            raise ValueError("Unexpected contact before seating")
        return None
    if not isinstance(near, dict) or not isinstance(reading, dict):
        raise ValueError("No contact frame")
    at, frame = reading["step"], reading["frame"]
    i, k = near["driver_index"], near["follower_index"]
    n = len(driver.numbers)
    if (
        type(at) is not int
        or not 0 <= at <= row["steps"]
        or len(frame) != 10
        or not all(type(x) is float and np.isfinite(x) for x in frame)
        or abs(frame[0] - at * raw["dt_ps"]) > 1e-10
        or frame[8] != row["clearance"]
        or frame[8] != raw["min_r_over_sigma"]
        or type(i) is not int
        or not 0 <= i < n
        or type(k) is not int
        or not n <= k < n + len(follower.numbers)
    ):
        raise ValueError("Bad contact frame or atom indices")
    j = k - n
    a, b = driver.numbers, follower.numbers
    x, y = int(a[i]), int(b[j])
    tooth = sites.get((y, *follower.xyz[j]))
    if (
        near["driver_z"] != x
        or near["follower_z"] != y
        or trace["variable_tooth"] != tooth
        or row["closest_tooth"] != tooth
    ):
        raise ValueError("Changed element or contact tooth")
    left = _rotate(driver.xyz, frame[1])
    right = _rotate(follower.xyz, frame[2]) + [raw["span_angstrom"], 0, raw["axial_angstrom"]]
    delta = right[j] - left[i]
    distance = float(np.linalg.norm(delta))
    width = raw["sigma_multiplier"]
    sigma = (3.4 - 0.375 * ((x == 1) + (y == 1))) * width
    if (
        not 0.95 <= width <= 1.05
        or not abs(distance / sigma - frame[8]) < 1e-10
        or len(near["delta_angstrom"]) != 3
        or not np.allclose(delta, near["delta_angstrom"], rtol=0, atol=1e-10)
        or not all(
            abs(near[key] - v) < 1e-10
            for key, v in [
                ("distance_angstrom", distance),
                ("sigma_angstrom", sigma),
                ("r_over_sigma", distance / sigma),
                ("delta_from_floor_A", distance - 0.68 * sigma),
            ]
        )
    ):
        raise ValueError("Different atom separation")
    _check_gap(left, right, a, b, width, frame[8])
    return left[i].copy(), right[j].copy()


def frames(lab, keys, lookup):
    choices = variable_sites(lab)
    previous = None
    counts = Counter()
    for key in keys:
        word = key[0]
        if word != previous:
            follower = lab.follower(word)
            previous = word
        row = lookup[key]
        pair = contact(lab.driver, follower, choices, row)
        tooth = row["closest_tooth"]
        counts["unseated" if pair is None else "shared" if tooth is None else str(tooth)] += 1
    return dict(counts)


def recover(order, lookup):
    """Reverse the flattening of all three original archives, including closest contacts."""
    opposite = {}
    shared = []
    newer = []
    for key in order["opposite"]:
        word, i, b, t = key
        r = lookup[key]
        raw, aux = raw_item(r)
        if aux is None:
            raise ValueError("Missing closest contact trace")
        opposite.setdefault(word, []).append(
            dict(
                key=[teeth.LOADS.index(b), i // 8, t],
                result=raw,
                **aux,
                ok=r["passed"],
                blocked=r["over_budget"] and not r["failures"],
            )
        )
    for j in range(0, len(order["shared"]), 2):
        pair = order["shared"][j : j + 2]
        parts = []
        for k in pair:
            r = lookup[k]
            parts.append(
                dict(drive=r["drive"], start=r["condition"], result=json.loads(r["record"]))
            )
        shared.append([*pair[0][:2], *parts])
    for w, i, b, t in order["steps"]:
        newer.append(
            dict(
                key=[bt.ROLES[w], i, loads.LOADS.index(b), t],
                result=json.loads(lookup[w, i, b, t]["record"]),
            )
        )
    return {"opposite": opposite, "shared": shared, "steps": newer}


def checks(docs, coverage, order, lookup):
    for k, raw in recover(order, lookup).items():
        actual = gains.p.game.stamp(raw) if k == "shared" else d.stamp(raw)
        if actual != docs[k]["payload"]:
            raise ValueError("Recovered raw measurements differ for " + k)
    expect(d.stamp(coverage), docs["steps"]["coverage"])
    older = {(r["role"], r["start"]): r for r in coverage}
    for key in order["reference"]:
        w, i, b, t = key
        row = lookup[key]
        stored = older[bt.ROLES[w], i]["at_5fs" if t == "5fs" else "at_1p25fs"]
        if bool(stored >> loads.LOADS.index(b) & 1) != row["passed"]:
            raise ValueError("Historical launch disagrees with the coverage record")
    for k in FRESH:
        n = sum(lookup[key]["steps"] for key in order[k])
        if n != docs[k]["integration_steps" if k == "opposite" else "steps"]:
            raise ValueError("Trajectory duration changed")
    signs = {
        (w, teeth.LOADS.index(b), i // 8, s): lookup[w, i, b, s]["passed"]
        for w, i, b, s in order["opposite"]
    }
    pair = teeth.summary(signs, docs["move_plan"])
    bt.audit.expect(docs["opposite"], **pair)
    cases = gains.keys(docs["gain_plan"])
    results = {s: {(w, i): lookup[w, i, 925, s]["passed"] for w, i in cases} for s in gains.FINE}
    edits = gains.comparison(docs["gain_plan"], results)
    expect(docs["shared"]["results"], edits)
    more = {
        (bt.ROLES[w], i, loads.LOADS.index(b), t): lookup[w, i, b, t]["passed"]
        for w, i, b, t in order["steps"]
    }
    counted = steps.compare(*steps.grid(coverage), more)
    bt.audit.expect(docs["steps"], **counted)
    return dict(
        switches=pair["primary"],
        five=pair["all_five"],
        repairs=edits["passing"],
        survivors=counted["remaining"],
        patterns=counted["patterns"],
    )


def overview(docs):
    """Summary that can be verified against the public reports before loading trajectories."""
    return dict(
        switches=docs["opposite"]["primary"],
        five=docs["opposite"]["all_five"],
        repairs=docs["shared"]["results"]["passing"],
        survivors=docs["steps"]["remaining"],
        patterns=docs["steps"]["patterns"],
    )


def validate(order, groups, measurements, moments, spec):
    lookup = {}
    for group in PARTS:
        for key, row in zip(order[group], measurements[group], strict=True):
            w, i, brake, t = key
            raw, closest = raw_item(row)
            if group != "opposite" and closest is not None:
                raise ValueError("Extra contact record")
            role = bt.ROLES.get(w, group)
            if w not in groups.get(group, groups["reference"]):
                raise ValueError("Bad wheel family")
            expect(row, variant(w, role, i, brake, t, raw, moments[w], spec, nearest=closest))
            lookup[key] = row
    return lookup


def replay(db):
    docs, pins = joined.documents(db, PLANS)
    base = require(docs, pins)
    lab = geometry(db)
    groups = families(docs["move_plan"], docs["gain_plan"])
    bt.verify_table(db, "starts", "settings", bt.gear.starts())
    moments = {}
    ordered = [(k, w) for k, words in groups.items() for w in words]
    for (part, w), row in zip(ordered, joined.rows(db, "wheels", "geometry"), strict=True):
        follower = lab.follower(w)
        if (
            row["drawing"] != w
            or row["role"] != bt.ROLES.get(w, part)
            or row["pair_mDa"] != lab.driver.mass_mDa + follower.mass_mDa
            or row["atoms"] != len(lab.driver.numbers) + len(follower.numbers)
            or row["driver"] != lab.driver.signature()
            or row["follower"] != follower.signature()
            or physical(follower, w) != (row["moment_Da_A2"], row["period"])
        ):
            raise ValueError("Different wheel")
        if part != "shared":
            designs = base if part == "reference" else docs["opposite"]["drawings"]
            bt.audit.expect(
                designs[w],
                name=w,
                driver=row["driver"],
                follower=row["follower"],
                mass_mDa=row["pair_mDa"],
            )
            if (row["moment_Da_A2"], row["period"]) != (
                designs[w]["moment_Da_A2"],
                designs[w]["period"],
            ):
                raise ValueError("Different moment or period")
        moments[w] = row["moment_Da_A2"]
    coverage = list(joined.rows(db, "coverage", "reference"))
    order = schedule(docs, coverage)
    rows = {k: flights(db, k) for k in PARTS}
    lookup = validate(order, groups, rows, moments, docs["service"])
    observed = frames(lab, order["opposite"], lookup)
    expect(docs["opposite"]["nearest_by_tooth"], observed)
    recovered = checks(docs, coverage, order, lookup)
    expect(overview(docs), recovered)
    bands = {k: [] for k in NAMES}
    for k, value in groupings(coverage, order, lookup):
        bands[k].append(value)
    for k, seq in bands.items():
        bt.verify_table(db, "matched", k, seq)
    return dict(
        wheels=len(moments),
        launches=len(lookup),
        new=sum(len(order[k]) for k in FRESH),
        nearest_by_tooth=observed,
        passed={k: sum(lookup[q]["passed"] for q in order[k]) for k in PARTS},
        patterns_by_group={k: dict(Counter(v["pattern"] for v in seq)) for k, seq in bands.items()},
        results=recovered,
    )
