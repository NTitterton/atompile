"""Five chosen rims, 128 starts and 15 launches per start in Finalist Starts.

These three integration steps test numerical agreement on the same machines.
The two earlier settings and 421 individual refinements have appeared before.
"""

from __future__ import annotations

import json
from collections import Counter

from . import brake_replay as audit
from . import contact_checks as contacts
from . import five_brakes as game
from . import rim_replays as rims
from . import third_grid as grid

joined, geometry = game.joined, game.geometry
d, loads = grid.d, grid.loads
expect = audit.expect
equal = rims.equal
NAME = "finalist-starts"
DIRECTORY = joined.root(NAME)
NAMES = {
    "uniform": "0000000000000000",
    "learned": "1000000000010000",
    "search": "0000000103000000",
    "league": "1010100000010101",
    "local": "0010000001000000",
}
ROLES = {w: k for k, w in NAMES.items()}
PLANS = {
    **{k: game.PLANS[k] for k in ("rules", "service", "limits", "recipe", "history", "original")},
    "policy": "rules-eight-moves",
    "step_rules": "rules-brake-steps",
    "two_choices": "brake-refined",
    "eight_choices": "eight-results",
    "two": "brake-finals",
    "eight": "eight-finals",
    "steps": "brake-steps",
    "protocol": "rules-third-grid",
    "plan": "third-grid-plan",
    "result": "third-grid",
}
PINS = {
    **{k: contacts.bt.PINS[k] for k in ("service", "limits", "recipe", "history")},
    "original": contacts.bt.PINS["primary"],
    "rules": d.PIN,
    "policy": grid.whole.e.PIN,
    "step_rules": grid.earlier.PIN,
    "protocol": grid.PIN,
    "steps": "8b3698c0f338b1cf5fa433010f81593580b0df421122d9a5edc80090a3648fb2",
    "two_choices": "f673520ba47deedb7740276dd8bd09928446d25f369e7c200ac41eb5d55108d1",
    "eight_choices": "1bab70de98041ee2fab99215cc6cc8f27f03acf5edb77424a4ac3bf3b9e51689",
    "two": "b247bcc9451f0c43c192d4f54f09a9cbf6bd2fa1fa92144886d3307c559d6ee8",
}
# Sorted 1 fs records taken from the earlier measurement archive for these drawings.
EARLY = "40bdab0d66d8cd4f083e35121c48e6b935ddc37381d21eba8a6cd426896b4590"
RAW = ("history", "original", "two", "eight", "steps", "result")
PARTS = {"reference": 1280, "two": 2560, "eight": 2560, "prior": 421, "additional": 2779}
SEGMENTS = {
    "uniform": "reference",
    "learned": "two",
    "search": "two",
    "league": "eight",
    "local": "eight",
}


def sizes():
    return dict(
        plans=dict(settings=len(PLANS)),
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        wheels=dict(geometry=5),
        starts=dict(settings=128),
        launches=dict(PARTS),
        coverage=dict(recorded=640),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply the trusted Finalist Starts digest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != sizes():
        raise ValueError("Different coverage or launch inventory")
    return db


def require(docs, pins):
    if (
        tuple(docs) != tuple(PLANS)
        or set(pins) != set(PLANS)
        or any(pins[k] != v for k, v in PINS.items())
        or any(not d.fingerprint(h) for h in pins.values())
    ):
        raise ValueError("Different fixed wheels or study digests")
    for k in RAW:
        if not d.fingerprint(docs[k]["archive"]):
            raise ValueError("Missing earlier trajectory digest")
    for part, rule in (("two", "rules"), ("eight", "policy")):
        choices = part + "_choices"
        expect(
            docs[part],
            protocol=pins[rule],
            finalists=pins[choices],
            nominations=docs[choices]["nominations"],
            loads=list(loads.LOADS),
            kernels=docs["steps"]["kernels"],
            names=sorted(NAMES[role] for role in NAMES if SEGMENTS[role] == part),
        )
    expect(docs["steps"], rules=pins["step_rules"], recorded=1185)
    nominees = grid.nominations(docs["two"], docs["eight"])
    equal(
        {k: v["drawing"] for k, v in nominees.items()},
        {k: w for k, w in NAMES.items() if k != "uniform"},
    )
    plan = docs["plan"]
    drawings = {
        grid.REF: docs["original"]["drawings"][grid.REF],
        **docs["two"]["drawings"],
        **docs["eight"]["drawings"],
    }
    expect(
        plan,
        entries=nominees,
        protocol=grid.PIN,
        drawings=drawings,
        full=3200,
        launches=2779,
        reused=421,
        sources={k: pins[k] for k in ("two", "eight", "steps")},
        kernels=docs["steps"]["kernels"],
    )
    expect(
        docs["result"],
        plan=pins["plan"],
        protocol=grid.PIN,
        entries=nominees,
        reused=421,
        recorded=2779,
        repeated=2779,
    )
    return plan


def wheels(lab, plan):
    return contacts.wheels(lab, {k: [w] for k, w in NAMES.items()}, plan["drawings"])


def matched(db, role="uniform"):
    """Read just coverage/recorded for one of five wheels."""
    if role not in NAMES:
        raise ValueError("Unknown wheel")
    count = 0
    for q in joined.rows(db, "coverage", "recorded"):
        if q["role"] != role:
            continue
        if q["start"] != count or q["drawing"] != NAMES[role]:
            raise ValueError("Missing or reordered start")
        masks = q["masks"]
        if len(masks) != 3 or any(type(v) is not int or not 0 <= v <= 31 for v in masks):
            raise ValueError("Expected five brake bits")
        flags = [v == 31 for v in masks]
        expect(
            q, pattern="".join(str(int(v)) for v in flags), before=all(flags[:2]), passed=all(flags)
        )
        count += 1
        yield q
    if count != 128:
        raise ValueError("Expected every start")


def inspect(db, role, start):
    """Use only this wheel's two-step source and the applicable 1 fs partitions."""
    if role not in NAMES or type(start) is not int or not 0 <= start < 128:
        raise ValueError("Choose a wheel and a start number")
    trials = {}
    for part in (SEGMENTS[role], *(["prior"] if role == "uniform" else []), "additional"):
        for row in joined.rows(db, "launches", part):
            if row["drawing"] != NAMES[role] or row["start"] != start:
                continue
            key = row["step_fs"], row["brake_pN_nm"]
            if key in trials:
                raise ValueError("Duplicate launch")
            trials[key] = dict(**row, source=part)
    keys = [(t, v) for t in (5, 1.25, 1) for v in loads.LOADS]
    if set(keys) != set(trials):
        raise ValueError("Incomplete 15-launch comparison")
    return [trials[k] for k in keys]


def first_layers(parts, docs):
    """Check all source batches and recompute each original nomination verdict."""
    spec = docs["service"]
    meta = docs["original"]["drawings"][grid.REF]
    ref = audit.reconstruct(parts["reference"], [grid.REF], {grid.REF: meta}, spec)
    if d.stamp(ref) != audit.REFERENCE_TRACES:
        raise ValueError("Different reference payload")
    baseline = audit.reference_band(meta, ref, spec)
    bands = {grid.REF: baseline}
    for k, module in (("two", grid.two), ("eight", grid.whole)):
        release = docs[k]
        data = rims.groups(parts[k], release["names"], release["drawings"], spec)
        scores = module.join(release["drawings"], data, spec)
        original = module.grade(baseline, scores, docs[k + "_choices"])
        expect(
            release,
            **original,
            payload=d.stamp(data),
            recorded=len(data) * 8,
            repeated=len(data) * 8,
            reused=len(ref) * 8,
            steps=sum(r["result"]["steps"] for t in data for r in t["records"]),
        )
        bands.update(scores)
    if set(bands) != set(ROLES):
        raise ValueError("Unexpected starting wheels")
    return bands


def decode_latest(key, raw, drawings, spec):
    w, i, j, t = key
    if t != grid.STEP:
        raise ValueError("Need a 1 fs refinement")
    score = grid.trial(key, raw, spec, drawings[w]["moment_Da_A2"])
    a, b, c = loads.CODE[i]
    return dict(
        drawing=w,
        step_fs=1.0,
        brake_pN_nm=float(loads.LOADS[j]),
        start=i,
        opening=a,
        drive=b,
        condition=c,
        status=score["status"],
        passed=score["ok"],
        supply_eV=score["supply_eV"],
        work_eV=score["work_eV"],
        uniform_eV=score.get("uniform_eV"),
        torque_pN_nm=score["mean_torque_pN_nm"],
        record=d.encode(raw).decode(),
    ), score


def third_parts(rows, drawings, spec):
    raw = []
    trials = {}
    for row in rows:
        step = row["step_fs"]
        if type(step) is not float or step != 1.0:
            raise ValueError("Expected 1 fs")
        key = (row["drawing"], row["start"], loads.LOADS.index(row["brake_pN_nm"]), grid.STEP)
        if key in trials:
            raise ValueError("Duplicate third-grid launch")
        result = json.loads(row["record"])
        item, trials[key] = decode_latest(key, result, drawings, spec)
        equal(row, item)
        raw.append(dict(key=list(key), result=result))
    return raw, trials


def recover_prior(rows, plan, spec):
    history, extra = third_parts(rows, plan["drawings"], spec)
    if d.stamp(history) != EARLY or d.stamp(sorted(extra)) != plan["prior"]:
        raise ValueError("Changed 1 fs history")
    queue = grid.jobs(sorted(plan["drawings"]), extra)
    if d.stamp(queue) != plan["order"] or len(queue) != PARTS["additional"]:
        raise ValueError("Changed queue")
    return extra, queue


def verdict(parts, docs):
    plan = docs["plan"]
    first = first_layers(parts, docs)
    prev, jobs = recover_prior(parts["prior"], plan, docs["service"])
    new, more = third_parts(parts["additional"], plan["drawings"], docs["service"])
    if list(more) != jobs:
        raise ValueError("Out-of-order third grid")
    extra = {**prev, **more}
    results = grid.grade(plan["entries"], first, extra)
    expect(
        docs["result"],
        **results,
        steps=sum(v["result"]["steps"] for v in new),
        states=dict(Counter(v["status"] for v in extra.values())),
        payload=d.stamp(new),
    )
    return grid.extended(first, extra), set(prev)


def coverage(bands, prior):
    """A low bit is the lightest brake. Store successful work sums only for full steps."""
    for role, w in NAMES.items():
        band = bands[w]
        for i, case in enumerate(loads.CODE):
            masks = []
            inputs = []
            work = []
            for t in grid.ORDER:
                group = [b[t][case] for b in band]
                bits = sum(1 << j for j, x in enumerate(group) if x["ok"])
                masks.append(bits)
                inputs.append(sum(v["supply_eV"] for v in group) if bits == 31 else None)
                work.append(sum(v["uniform_eV"] for v in group) if bits == 31 else None)
            old = sum(1 << j for j in loads.STEPS if (w, i, j, grid.STEP) in prior)
            ok = [v == 31 for v in masks]
            yield dict(
                drawing=w,
                role=role,
                start=i,
                opening=case[0],
                drive=case[1],
                condition=case[2],
                masks=masks,
                prior_mask=old,
                before=all(ok[:2]),
                passed=all(ok),
                pattern="".join(str(int(v)) for v in ok),
                supply_eV=inputs,
                uniform_eV=work,
            )


def summary(docs):
    res = docs["result"]
    return dict(
        launches=sum(PARTS.values()),
        old=res["reused"],
        additional=res["recorded"],
        primary=res["primary"],
        qualified=res["qualified"],
        steps=res["steps"],
        payload=res["payload"],
        earlier={k: res["counts"][w]["earlier"] for k, w in NAMES.items()},
        strict={k: res["counts"][w]["strict"] for k, w in NAMES.items()},
        patterns={k: res["counts"][w]["start_patterns"] for k, w in NAMES.items()},
    )


def replay(db):
    """Reconstruct the atom signatures, 640 case rows and all three comparisons."""
    docs, pins = joined.documents(db, PLANS)
    plan = require(docs, pins)
    lab = geometry(db)
    lab.verify()
    rims.verify_table(db, "starts", "settings", game.starts())
    rims.verify_table(db, "wheels", "geometry", wheels(lab, plan))
    parts = {k: joined.rows(db, "launches", k) for k in PARTS}
    bands, prior = verdict(parts, docs)
    rims.verify_table(db, "coverage", "recorded", coverage(bands, prior))
    return summary(docs)
