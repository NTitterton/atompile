"""Plan unique, balanced motion trials from committed paths and verify their scores."""

from __future__ import annotations

from pathlib import Path

from . import brake_scores as score
from . import eight_choices as votes
from .fetch import digest

e, d = votes.e, votes.d
PANELS = {"coarse": ("20fs",), "fine": tuple(d.loads.PANELS)}
OUT = {"coarse": e.COARSE, "fine": e.FINE}
LIMIT = 29_000_000
N = score.N


def files():
    return {
        **votes.sources(),
        __name__: digest(Path(__file__)),
        score.__name__: digest(Path(score.__file__)),
    }


def requested(frames, original, mode):
    if mode not in PANELS or set(frames) != set(e.PLAYERS) or len(original) != e.N:
        raise ValueError("Incomplete set of proposals")
    names = list(original)
    for player in e.PLAYERS:
        path = frames[player]
        if len(path) != e.MOVES + 1 or any(len(r) != e.N for r in path) or path[0] != original:
            raise ValueError("Missing path or different starting point")
        for frame in path[1:] if mode == "coarse" else path[-1:]:
            names.extend(frame)
    if d.REFERENCE not in names:
        raise ValueError("Absent repeating control")
    for w in names:
        d.s.number(w)
    return names


def layout(mode, answers, original, past, blocked):
    names = requested(answers["frames"], original, mode)
    words = sorted(set(names))
    cyclic = {w: e.cycle(w) for w in words}
    denied = [w for w in words if d.s.number(w) in blocked]
    historical = [w for w in words if cyclic[w] in past]
    if set(original) & (set(denied) | set(historical)) or d.REFERENCE in denied:
        raise ValueError("Forbidden reference or starting geometry")
    valid = sorted(set(words) - set(denied))
    return dict(
        requests=len(names),
        inventory=d.stamp(names),
        distinct=len(words),
        rotations=len(set(cyclic.values())),
        historical=historical,
        invalid=denied,
        order=d.stamp(valid),
        simulated=len(valid),
    ), valid


def verify_layout(mode, answers, original, plan):
    names = requested(answers["frames"], original, mode)
    words = sorted(set(names))
    old, invalid = plan["historical"], plan["invalid"]
    if (
        any(s != sorted(set(s)) or not set(s) <= set(words) for s in (old, invalid))
        or set(original) & (set(old) | set(invalid))
        or d.REFERENCE in invalid
    ):
        raise ValueError("Unknown, duplicated or disallowed drawing")
    kept = sorted(set(words) - set(invalid))
    rotations = {w: e.cycle(w) for w in words}
    classes = {rotations[w] for w in old}
    if old != [w for w in words if rotations[w] in classes] or plan != dict(
        requests=len(names),
        inventory=d.stamp(names),
        distinct=len(words),
        rotations=len(set(rotations.values())),
        historical=old,
        invalid=invalid,
        order=d.stamp(kept),
        simulated=len(kept),
    ):
        raise ValueError("Unexpected simulation layout")
    return kept


def decode(mode, data, words):
    if type(data) is not dict or sorted(data) != words or mode not in PANELS:
        raise ValueError("Expected the complete balanced wheel inventory")
    out = {}
    for word in words:
        d.s.number(word)
        if set(data[word]) != set(PANELS[mode]):
            raise ValueError("Incomplete simulation resolution record")
        out[word] = {k: score.Result.unpack(value) for k, value in data[word].items()}
    return out


def quality(mode, readings):
    if mode not in PANELS:
        raise ValueError("Unknown sampling mode")
    if readings is None:
        return dict(credit=0, robust=0, score=0.0, mask="0" * 32)
    if set(readings) != set(PANELS[mode]):
        raise ValueError("Wrong scoring resolution")
    if mode == "fine":
        return score.dual(*(readings[k] for k in PANELS[mode]))
    row = readings["20fs"]
    credit = int(row.rewards().sum())
    return dict(
        credit=credit,
        robust=row.robust.bit_count(),
        score=credit / (score.S * N),
        mask=f"{row.robust:032x}",
    )


def totals(mode, rows):
    if d.REFERENCE not in rows:
        raise ValueError("Missing control gear")
    ratings = [quality(mode, v) for v in rows.values()]
    attempts = score.WIDTH * N * len(PANELS[mode]) * len(rows)
    return dict(
        launches=attempts,
        repeats=attempts,
        starts=len(rows) * N,
        robust=sum(v["robust"] for v in ratings),
        credit=sum(v["credit"] for v in ratings),
        counts={
            k: dict(
                robust=sum(v[k].robust.bit_count() for v in rows.values()),
                passed=[
                    sum(v[k].masks[i].bit_count() for v in rows.values())
                    for i in range(score.WIDTH)
                ],
            )
            for k in PANELS[mode]
        },
        uniform=quality(mode, rows[d.REFERENCE]),
    )


def read(mode, pin, choices, answers, original):
    target = OUT[mode]
    doc = d.read(target, pin)
    job = doc["job"]
    if (
        doc["version"] != "eight-fields-1"
        or job["mode"] != mode
        or job["protocol"] != e.PIN
        or job["choices"] != choices
        or digest(e.ANSWERS) != choices
        or job["source"] != files()
        or job["plan"] != answers["job"]["plan"]
    ):
        raise ValueError("Unexpected trial source or study")
    words = verify_layout(mode, answers, original, doc["layout"])
    data = d.read(d.archive(target), doc["archive"], LIMIT, packed=True)
    rows = decode(mode, data, words)
    if d.stamp(data) != doc["payload"] or totals(mode, rows) != doc["summary"]:
        raise ValueError("Changed field measurements or summary")
    return doc, rows
