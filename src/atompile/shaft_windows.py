"""Replay seven shaft spacings and three overlapping tolerance windows on two wheels.

The old templates and 384 launches come from the feedback arms of Split Tolerance.
Use the full archive for replay, or read coverage alone to compare the three centers.
"""

from __future__ import annotations

import hashlib
import json
import math
from itertools import product

from . import mount_window as test

prior = test.prior
original = prior.previous
shaft = original.shaft
joined, encode = original.joined, prior.encode
SIGNALS = shaft.readings.READINGS
NAME = "shaft-windows"
DIRECTORY = joined.root(NAME)
PLANS = {
    **original.PLANS,
    "finer_rules": "rules-finer-mount",
    "finer": "finer-mount",
    "window_rules": "rules-mount-window",
    "result": "mount-window",
}
RAW = ("finer", "result")
PRIOR_DIGEST = "28cd17668fc32cd8d28eb81921013046d06a7f292abe9c7ff25dee24e3707a7d"
PINS = {
    "rules": prior.design.PIN,
    "test": "e1e46d7c3ea16dc0936363f9a56cde6eac223a3c04b641587f34f1394c403c69",
    "finer_rules": prior.PIN,
    "finer": "7e43cf6b0909d4e70d64c373b837fa9ae646a73444bdde54d19ba527ee7abfd1",
    "window_rules": test.PIN,
}
PARTS = {"reference": 384, "finer": 192, "moved": 768}
COUNT = dict(
    plans=dict(settings=len(PLANS)),
    rotors=dict(geometry=3),
    starts=dict(reference=384),
    launches=PARTS,
    coverage=dict(recorded=448),
    windows=dict(recorded=192),
)
ARMS = {a: k for k, a in test.KNOWN.items()}
CENTERS = dict(proposed=test.NEAR, intermediate=test.MID, original=test.ORIGINAL)


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply the trusted Shaft Windows digest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != COUNT:
        raise ValueError("Different shaft inventory")
    return db


def stamp(rows):
    return hashlib.sha256(encode(rows).encode()).hexdigest()


def same(actual, expected):
    if encode(actual) != encode(expected):
        raise ValueError("Changed trial data or score")


def expect(record, **values):
    same({k: record[k] for k in values}, values)


def require(docs, pins):
    if (
        tuple(docs) != tuple(PLANS)
        or set(pins) != set(PLANS)
        or any(pins[k] != v for k, v in PINS.items())
        or not all(map(joined.valid, pins.values()))
    ):
        raise ValueError("Changed mounting protocol or earlier results")
    original.require(docs, pins)
    result = docs["result"]
    earlier = docs["finer"]
    expect(docs["finer_rules"], parent_report=pins["test"])
    expect(docs["window_rules"], earlier=pins["test"], protocol=prior.PIN, manifest=test.MANIFEST)
    expect(
        earlier, manifest=test.MANIFEST, protocol=prior.PIN, measured=192, repeated=192, reused=384
    )
    expect(
        result,
        version=docs["window_rules"]["version"],
        manifest=test.MANIFEST,
        protocol=test.PIN,
        previous=pins["finer"],
        measured=768,
        repeated=768,
        reused=576,
        poses=128,
    )
    expect(earlier, **result["earlier"])
    if any(not joined.valid(docs[k][f]) for k, f in product(RAW, ("archive", "payload"))) or set(
        result["earlier"]
    ) != set(earlier) - {
        "payload",
        "archive",
        "steps",
        "controller_steps",
        "measured",
        "repeated",
        "reused",
        "original",
        "all_three",
        "last_two",
        "by_step",
        "primary",
        "strict",
        "patterns",
        "changes",
        "changed_first",
        "changed_last",
    }:
        raise ValueError("Changed earlier metadata or missing measurement digests")
    return docs["child"]["drawings"]


def source_key(case):
    """Look up a reference independent of an output trajectory."""
    w, a, j, s, t = case
    if (
        w not in test.WHEELS
        or type(a) not in (float, int)
        or a not in test.SPANS
        or type(j) is not int
        or (j, s) not in test.STARTS
        or t not in test.STEPS
    ):
        raise ValueError("Expected one wheel, spacing, signed opening and time step")
    if a in ARMS:
        return w, ARMS[a], j, s, "1.25fs" if t == prior.FINE else t
    return test.template((w, float(a), j, s, t))


def schedule(part):
    if part == "reference":
        for i, ((w, arm, j, t), s) in enumerate(product(original.groups(), prior.DIRECTIONS)):
            if arm != "step":
                yield (w, test.KNOWN[arm], j, s, t), i
    elif part == "finer":
        for w, arm, j, s in prior.TRIES:
            yield (w, test.KNOWN[arm], j, s, prior.FINE), None
    elif part == "moved":
        for case in test.TRIES:
            yield case, None
    else:
        raise ValueError("Unknown measurement group")


def template_map(starts, parts, drawings):
    index = {}
    polar = original.polar(parts["S8"])
    for ((w, a, j, s, t), number), row in zip(schedule("reference"), starts, strict=True):
        arm = ARMS[a]
        source = json.loads(row["settings_json"])
        moment = drawings[w]["moment_Da_A2"]
        same(row, original.setting(number, (w, arm, j, t, s), source, moment, polar))
        index[w, arm, j, s, t] = row
    if len(index) != 384:
        raise ValueError("Lost a reference start")
    return index


def settings(start, case):
    if (*prior.key(start), start["step"]) != source_key(case):
        raise ValueError("Unmatched reference launch")
    if case[1] in ARMS:
        return prior.source(start, case[-1])
    return test.setup(start, case)


def split(case, start, release, raw):
    """Keep controller samples in typed columns. Retain complete state boundaries."""
    w, a, j, s, t = case
    src = settings(start, case)
    if a in ARMS:
        score = prior.grade(start, t, release, raw)
    else:
        score = test.decode(
            start, case, dict(source_id=start["id"], settings=src, release=release, raw=raw)
        )
    small = raw
    samples = []
    if raw is not None:
        head = raw["startup"]
        samples = head["travel"]
        small = dict(raw, startup={k: v for k, v in head.items() if k != "travel"})
    return dict(
        drawing=w,
        span_A=a,
        position=j,
        direction=s,
        step=t,
        id=start["id"],
        seated=release["angle"] is not None,
        passed=score["ok"],
        steps=score["steps"],
        failed_window=score["first_failure"],
        late_speed=score["late"],
        faults=score["failed"],
        credit_eV=score["work_eV"],
        release_json=encode(release),
        record_json=encode(small),
        **{k: [v[i] for v in samples] for i, k in enumerate(SIGNALS)},
    ), score


def recover(row):
    """Restore the recorded release and motion record including the feedback history."""
    return shaft.recover(row, row)


def check_part(part, rows, templates, seats, doc):
    """Recover each source record in its original order and recompute scores."""
    tape = []
    scores = {}
    for (case, _), row in zip(schedule(part), rows, strict=True):
        start = templates[source_key(case)]
        release, raw = recover(row)
        expected, score = split(case, start, release, raw)
        same(expected, row)
        same(seats.setdefault(case[:3], release), release)
        scores[case] = score
        if part == "reference":
            tape.append(dict(start=start, release=release, raw=raw))
        else:
            launch = dict(source_id=start["id"], release=release, raw=raw)
            if part == "finer":
                original_case = prior.key(start)
            else:
                original_case = case
                launch["settings"] = settings(start, case)
            tape.append(dict(case=list(original_case), launch=launch))
    if len(scores) != PARTS[part]:
        raise ValueError("Unexpected launch count")
    if part == "reference":
        if stamp(tape) != PRIOR_DIGEST:
            raise ValueError("Changed Split Tolerance measurements")
    else:
        expect(
            doc,
            payload=stamp(tape),
            steps=sum(v["steps"] for v in scores.values()),
            controller_steps=sum(v["drive_steps"] for v in scores.values()),
        )
    return scores


def grade(templates, launches, docs):
    if set(launches) != set(PARTS):
        raise ValueError("Missing launch group")
    seats = {}
    old = check_part("reference", launches["reference"], templates, seats, None)
    finer = check_part("finer", launches["finer"], templates, seats, docs["finer"])
    paired = {(*prior.key(templates[source_key(k)]), k[-1]): v for k, v in old.items()}
    extra = {prior.key(templates[source_key(k)]): v for k, v in finer.items()}
    expect(docs["finer"], **prior.compare(paired, extra))
    if len(seats) != 96:
        raise ValueError("Changed reference openings")
    moved = check_part("moved", launches["moved"], templates, seats, docs["result"])
    combined = old | finer
    if len(seats) != 224:
        raise ValueError("Changed seating count")
    new = [v for (_, a, _), v in seats.items() if a in test.NEW]
    expect(
        docs["result"],
        poses=len(new),
        unseated=sum(v["angle"] is None for v in new),
        **test.evaluate(combined, moved),
    )
    return combined | moved


def coverage(scores):
    for wheel, a, (j, s) in product(test.WHEELS, test.SPANS, test.STARTS):
        series = [scores[wheel, a, j, s, t] for t in test.STEPS]
        flags = "".join(str(int(r["ok"])) for r in series)
        credits = [r["work_eV"] for r in series]
        passed = flags == "111"
        yield dict(
            drawing=wheel,
            span_A=a,
            position=j,
            direction=s,
            earlier=a in ARMS,
            pattern=flags,
            passed=passed,
            work_eV=credits,
            credit_eV=min(credits) if passed else 0.0,
        )


def windows(rows):
    """Count each signed opening once per wheel and center, including all misses."""
    lookup = {}
    for (wheel, a, (j, s)), r in zip(
        product(test.WHEELS, test.SPANS, test.STARTS), rows, strict=True
    ):
        pattern = r["pattern"]
        same(
            {k: r[k] for k in ("drawing", "span_A", "position", "direction", "earlier", "passed")},
            dict(
                drawing=wheel,
                span_A=a,
                position=j,
                direction=s,
                earlier=a in ARMS,
                passed=pattern == "111",
            ),
        )
        credits = r["work_eV"]
        if (
            len(pattern) != 3
            or set(pattern) - {"0", "1"}
            or len(credits) != 3
            or any(
                not math.isfinite(v) or v < 0 or flag == "0" and v != 0
                for v, flag in zip(credits, pattern, strict=True)
            )
            or r["credit_eV"] != (min(credits) if r["passed"] else 0.0)
        ):
            raise ValueError("Different pass flags or credited work")
        lookup[wheel, a, j, s] = r
    for wheel, center, (j, s) in product(test.WHEELS, test.CENTERS, test.STARTS):
        spans = [center + d for d in test.OFFSETS]
        block = [lookup[wheel, a, j, s] for a in spans]
        yield dict(
            drawing=wheel,
            center_A=center,
            position=j,
            direction=s,
            spans_A=spans,
            passed=all(r["passed"] for r in block),
            patterns=[r["pattern"] for r in block],
            credit_eV=[r["credit_eV"] for r in block],
        )


def matched(db, wheel, center):
    """Read only coverage/recorded to reconstruct the 32 signed starts at this center."""
    if wheel not in test.WHEELS or center not in test.CENTERS:
        raise ValueError("Choose a measured wheel and nominal spacing")
    return [
        r
        for r in windows(joined.rows(db, "coverage", "recorded"))
        if r["drawing"] == wheel and r["center_A"] == center
    ]


def inspect(db, case):
    """Return a single verified start, including original geometry inputs and readings."""
    w, a, j, s, t = case
    wanted = source_key(case)
    part = ("finer" if t == prior.FINE else "reference") if a in ARMS else "moved"
    docs, pins = joined.documents(db, PLANS)
    drawings = require(docs, pins)
    parts = original.shapes(joined.rows(db, "rotors", "geometry"), drawings)
    starts = template_map(joined.rows(db, "starts", "reference"), parts, drawings)
    start = starts[wanted]
    key = (w, float(a), j, s, t)
    for (k, _), row in zip(schedule(part), joined.rows(db, "launches", part), strict=True):
        if k == key:
            release, raw = recover(row)
            expected, score = split(k, start, release, raw)
            same(expected, row)
            return dict(
                source=part,
                template=start,
                settings=settings(start, k),
                release=release,
                raw=raw,
                score=score,
            )
    raise ValueError("Missing launch")


def summary(docs):
    r = docs["result"]
    table = r["panels"]["all_three"]["wheels"]
    return dict(
        launches=sum(PARTS.values()),
        reference=r["reused"],
        moved=r["measured"],
        primary=r["primary"],
        steps=r["steps"],
        payload=r["payload"],
        patterns=r["patterns"],
        unseated=r["unseated"],
        complete={w: {k: table[w][k]["count"] for k in CENTERS} for w in test.WHEELS},
        work_eV_kDa={w: {k: table[w][k]["work_eV_kDa"] for k in CENTERS} for w in test.WHEELS},
    )


def replay(db):
    """Audit every start from the public data, without a native simulation library."""
    docs, pins = joined.documents(db, PLANS)
    drawings = require(docs, pins)
    parts = original.shapes(joined.rows(db, "rotors", "geometry"), drawings)
    starts = template_map(joined.rows(db, "starts", "reference"), parts, drawings)
    trials = {k: joined.rows(db, "launches", k) for k in PARTS}
    records = list(coverage(grade(starts, trials, docs)))
    for k, items in (("coverage", records), ("windows", windows(records))):
        for actual, expected in zip(joined.rows(db, k, "recorded"), items, strict=True):
            same(actual, expected)
    return summary(docs)
