"""Follow released coordinates across 24 trials, then recheck four repairs from independent zeros."""

from __future__ import annotations

import json

from . import gear_recovery as base
from . import load_sequences as seq
from . import steady_patch as patch

joined, st, s = base.joined, base.st, base.service
NAME = "repeated-loads"
DIRECTORY = joined.root(NAME)
PLANS = {
    "opposed": "opposed-loads-plan",
    "paths": "load-paths-plan",
    "service": "service-loads-plan",
    "before": "service-loads",
    "preparation": "rules-prepared-gears",
    "drawing": "return-exchange-plan",
    "original": "exchange-choices",
    "players": "return-exchange-choices",
    "screen": "return-exchange-screen",
    "prepared": "prepared-gears",
    "repair": "return-exchange",
    "history": "rules-load-sequences",
    "history_score": "load-sequences",
    "markers": "rules-rim-patch",
    "patch": "rim-patch-plan",
    "prior": "rim-patch",
    "exceptions": "rules-steady-patch",
    "observed": "steady-patch",
}
ACTIVE = ("untreated", "prepared", "screen", "repaired")
MODES, ROLES = seq.MODES, seq.ROLES
COUNTS = dict(
    plans=dict(settings=len(PLANS)),
    rotors=dict(geometry=10),
    references=dict(previous=len(ACTIVE), markers=1),
    trials=dict(steady=12, **{k: 6 for k in MODES}),
    cycles={k: 144 for k in MODES},
    loads=dict(steady=96),
)
LIMITS = dict(steady=204, **{k: 294 for k in MODES})


def canonical(x):
    return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":"))


def evidence(root=DIRECTORY, *, sha256=None):
    return joined.snapshot(root, NAME, sha256, COUNTS, LIMITS)


def check(d, h, partial=False):
    base.check_inputs(d, h)
    seq.validate(d["history"], d["preparation"], d["drawing"], d["players"])
    patch.select(d["exceptions"], d["screen"], d["prior"])
    if (
        h["history"] != seq.RULES
        or h["exceptions"] != patch.PIN
        or d["screen"]["inventory"] != h["drawing"]
        or d["screen"]["players"] != h["players"]
        or d["history"]["sources"]["reports/return-exchange-choices.json"] != h["players"]
        or d["exceptions"]["inputs"]["reports/return-exchange-screen.json"] != h["screen"]
        or d["exceptions"]["inputs"]["reports/rim-patch-plan.json"] != h["patch"]
        or d["exceptions"]["inputs"]["reports/rim-patch.json"] != h["prior"]
        or d["exceptions"]["inputs"]["configs/rim-patch.json"] != h["markers"]
        or d["prepared"]["protocol"] != h["preparation"]
    ):
        raise ValueError("Changed path or repair comparison")
    if not partial and (
        d["history_score"]["prepared"] != h["prepared"]
        or d["history_score"]["edited"] != h["repair"]
        or d["history_score"]["rules"] != h["history"]
        or d["observed"]["protocol"] != h["exceptions"]
        or d["repair"]["screen"] != h["screen"]
    ):
        raise ValueError("Incorrect baselines")


def plans(db):
    d, pins = joined.documents(db, PLANS)
    check(d, pins)
    return d, pins


def moves(d):
    return {base.score.name(d["drawing"], i): i for i in patch.MOVES}


def profiles(d):
    return {
        **d["service"]["profiles"],
        **{
            q["carbon_sha256"]: base.score.profile(q, d["service"]["calibration"])
            for i, q in enumerate(d["drawing"]["children"])
            if i in {*patch.MOVES, d["history"]["edit"]}
        },
    }


def inventory(db, d=None):
    if d is None:
        d, _ = plans(db)
    stock = st.inventory(db)
    expected = {"S8", *d["history"]["gears"].values(), *moves(d)}
    if len(expected) != 10 or set(stock) != expected:
        raise ValueError("Wrong drawings")
    info = profiles(d)
    for name, q in stock.items():
        if name != "S8" and (
            len(q["atomic_numbers"]) != info[name]["follower_atoms"]
            or q["pair_mDa"] != info[name]["mass_mDa"]
        ):
            raise ValueError("Different mass or follower")
    return stock


def previous(db):
    raw = {}
    for k, row in zip(ACTIVE, joined.rows(db, "references", "previous"), strict=True):
        if row["source"] != k:
            raise ValueError("Different independent reference")
        raw[k] = json.loads(row["record_json"])
    return raw


def reset(d, h, raw):
    outcome = base.calculate(d, h, raw)
    for source, key in (("prepared", "prepared"), ("repaired", "repair")):
        if any(d[key][k] != v for k, v in outcome[source].items()):
            raise ValueError("Changed independent measurements")
    results = {}
    for role, name in d["history"]["gears"].items():
        if role == "prepared":
            part, grade = "prepared", outcome["prepared"]["results"]["primary"]
        elif role == "edited":
            part, grade = "repaired", outcome["repaired"]["bodies"][str(d["history"]["edit"])]
        else:
            part, grade = "untreated", outcome["untreated"]["bodies"][name]
        levels = {k: {name: raw[part][k][name]} for k in s.LEVELS}
        results[role] = levels, seq.p.cycles(grade)
    return results


def history(d, paths, resets):
    report = seq.report(d["history"], paths, profiles(d), d["opposed"], resets)
    if any(d["history_score"][k] != v for k, v in report.items()):
        raise ValueError("Different sequence grades")
    return report


def exceptions(d, raw, records, markers):
    panel = d["opposed"]
    prof = profiles(d)
    archive = dict(records=records, **markers)
    result = patch.grade(
        d["exceptions"],
        d["drawing"],
        d["screen"],
        d["prior"],
        d["patch"],
        raw["screen"],
        d["before"],
        {k: prof[k] for k in moves(d)},
        panel["fields"],
        panel["limits"],
        archive,
    )
    if any(d["observed"][k] != v for k, v in result.items()):
        raise ValueError("Different patch assessment")
    return result


def sequence(row):
    yield "start", "zero", "zero.bin", row["zero"]
    for i, step in enumerate(row["steps"], 1):
        folder = f"cycle-{i:02d}"
        stem = str(seq.torque(step["level"], step["axis"]))
        action = step["pulse"]
        yield folder, "load", stem + ".bin", action
        if action["release"] is not None:
            yield folder, "release", stem + ".off.bin", action["release"]


def cycles_table(d, mode, results, baseline):
    for role in ROLES:
        decision = results["results"][role]
        for i, step in enumerate(decision["paths"][mode]["points"], 1):
            drift = step["cumulative"]
            pair = step["level"], step["axis"]
            yield dict(
                role=role,
                gear=decision["gear"],
                index=i,
                independent=baseline[role][1][pair]["passed"],
                torque_pN_nm=seq.torque(*pair),
                drift_A=drift["max_A"] if drift else None,
                energy_change_eV=drift["change_eV"] if drift else None,
                within=drift["within"] if drift else None,
                **{k: v for k, v in step.items() if k != "cumulative"},
            )


def loads_table(scores):
    for move in patch.MOVES:
        result = scores["bodies"][str(move)]
        for level, n in patch.task.LEVELS.items():
            block = result["shapes"][level]
            for pair, sign in s.AXES:
                tag = s.key(pair, sign)
                grade = result["levels"][level]["directions"][tag]
                if grade["load"] != sign * n:
                    raise ValueError("Inconsistent signed torque")
                yield dict(
                    move=int(move),
                    start=block["zero"]["shape"],
                    under=block[tag]["shape"],
                    after=block[tag + ".off"]["shape"],
                    **st.a.row(
                        result["carbon_sha256"], level, pair, sign * n, s.op.layout(pair), grade
                    ),
                )


def cycles(db, mode="descending"):
    if mode not in MODES:
        raise ValueError("Select a sequence")
    yield from joined.rows(db, "cycles", mode)


def trials(db, study, d=None):
    if d is None:
        d, _ = plans(db)
    if study == "steady":
        names = {k: patch.task.MASS for k in moves(d)}
        yield from joined.trials(db, study, s.LEVELS, names, 17)
        return
    if study not in MODES:
        raise ValueError("Unknown path order")
    offset = 0
    info = profiles(d)
    for role, v in zip(ROLES, joined.rows(db, "trials", study), strict=True):
        gear = d["history"]["gears"][role]
        raw = json.loads(v["record_json"])
        if (
            (v["study"], v["level"], v["gear"]) != (study, role, gear)
            or (raw["mode"], raw["role"], raw["gear"]) != (study, role, gear)
            or v["first_state"] != offset
            or not 0 <= v["saved"] <= 49
            or v["pair_mDa"] != info[gear]["mass_mDa"]
            or v["saved"] != sum(q["record"] is not None for *_, q in sequence(raw))
        ):
            raise ValueError("Different path index")
        offset += v["saved"]
        yield v
    if offset != db.counts["states"][study]:
        raise ValueError("Unassigned state")


def path_points(item, rotor, rows, d):
    if (
        item["gear"] != rotor["gear"]
        or item["pair_mDa"] != rotor["pair_mDa"]
        or item["drawing"] != rotor["drawing"]
        or st.a.signals.identity(rotor) != rotor["drawing"]
    ):
        raise ValueError("Different gear")
    raw = json.loads(item["record_json"])
    z, x = st.atoms.numbers_and_positions(rotor)
    iterator = iter(rows)
    count = 0

    def obtain(folder, phase, rec):
        row = next(iterator, None)
        if (
            row is None
            or (row["step"], row["phase"]) != (folder, phase)
            or any(row[k] != item[k] for k in ("drawing", "gear", "level"))
            or row["state_sha256"] != rec["state_sha256"]
        ):
            raise ValueError("Changed path state")
        return st.atoms.array(len(z), st.atoms.packed(row), row["state_sha256"])

    zero = raw["zero"]
    if zero["record"] is not None:
        data = obtain("start", "zero", zero["record"])
        count += 1
        st.a.signals.compare(
            zero["audit"], st.free_states.compare(z, x, 0, zero["record"], data, data[:, :3])
        )
        yield st.Point(rotor, "start", "zero", zero["record"], data, None, data)
        first = data
        previous = data
        src = zero["record"]
    else:
        src = None
    limits = d["opposed"]["limits"]
    for j, step in enumerate(raw["steps"], 1):
        if src is None or step["from"] != src["state_sha256"]:
            raise ValueError("Broken predecessor")
        folder = f"cycle-{j:02d}"
        w = s.op.layout(step["axis"][:2])
        pulse = step["pulse"]
        entry = pulse["record"]
        prior = src
        src = None
        if entry is None:
            if pulse["release"] is not None or step["drift"] is not None:
                raise ValueError("Missing load")
            continue
        loaded = obtain(folder, "load", entry)
        count += 1
        st.a.signals.compare(pulse["audit"], s.check(z, x, w, previous, loaded, entry))
        yield st.Point(rotor, folder, "load", entry, loaded, w, previous)
        released = pulse["release"]
        if released is None or released["record"] is None:
            if step["drift"] is not None:
                raise ValueError("Unmeasured return")
            continue
        end = released["record"]
        data = obtain(folder, "release", end)
        count += 1
        tests = st.ss.check(z, x, w, loaded[:, :3], data, end)
        proof = st.ss.off(z, previous, loaded, data, prior, entry, end, tests, w, x)
        st.a.signals.compare(released["audit"], proof)
        st.a.signals.compare(step["drift"], seq.movement(z, first, data))
        yield st.Point(rotor, folder, "release", end, data, w, previous)
        if j < len(raw["steps"]):
            src = seq.p.prior.center(released, limits)
            previous = data
    if count != item["saved"] or next(iterator, None) is not None:
        raise ValueError("Unexpected path length")


def points(db, item, *, stock=None, docs=None):
    if docs is None:
        docs, _ = plans(db)
    if stock is None:
        stock = inventory(db, docs)
    if item["study"] == "steady":
        yield from joined.endpoints(db, item, "service", stock)
    elif item["study"] in MODES:
        yield from path_points(item, stock[item["gear"]], joined.slice_rows(db, item), docs)
    else:
        raise ValueError("Unknown sequence")


def replay(db):
    d, h = plans(db)
    resets = previous(db)
    initial = reset(d, h, resets)
    paths = {k: {} for k in ROLES}
    for mode in MODES:
        for item in trials(db, mode, d):
            paths[item["level"]][mode] = json.loads(item["record_json"])
    visits = history(d, paths, initial)
    for mode in MODES:
        if list(cycles(db, mode)) != list(cycles_table(d, mode, visits, initial)):
            raise ValueError("Different path decisions")
    records = {k: {} for k in s.LEVELS}
    for item in trials(db, "steady", d):
        records[item["level"]][item["gear"]] = json.loads(item["record_json"])
    (row,) = joined.rows(db, "references", "markers")
    if row["source"] != "steady":
        raise ValueError("Changed patch markers")
    markers = json.loads(row["record_json"])
    assessment = exceptions(d, resets, records, markers)
    joined.loads(db, "steady", loads_table(assessment))
    return visits, assessment
