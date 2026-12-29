"""Read Open Exchange submissions independently of model and simulator code."""

from __future__ import annotations

import numpy as np

from . import exchange_strategy as a

t, api = a.t, a.api
PLAYERS = (*t.DESIGNERS, *t.TESTERS)


def width(name, n):
    if name not in PLAYERS:
        raise ValueError("Unknown player")
    return 8 if name in t.TESTERS else n + 8 * (name == "base")


def compact(raw, rows):
    if not rows or set(raw) != set(PLAYERS):
        raise ValueError("Wrong participant set")
    result = {}
    for name in PLAYERS:
        z = np.asarray(raw[name])
        if (
            z.dtype != np.float32
            or z.shape != (len(rows), width(name, a.WIDTH))
            or not np.isfinite(z).all()
        ):
            raise ValueError("Unexpected score block")
        tiny = []
        for i, row in enumerate(rows):
            n = len(row["chains"])
            if name in t.TESTERS:
                tiny.append(z[i].tolist())
                continue
            if z[i, n : a.WIDTH].any():
                raise ValueError("Scored a padding query")
            tiny.append(z[i, :n].tolist() + (z[i, a.WIDTH :].tolist() if name == "base" else []))
        result[name] = tiny
    return result


def expand(raw, rows):
    if not 1 <= len(rows) <= 440 or set(raw) != set(PLAYERS):
        raise ValueError("Incomplete submission")
    out = {}
    for name in PLAYERS:
        result = np.zeros((len(rows), width(name, a.WIDTH)), dtype=np.float32)
        if len(raw[name]) != len(rows):
            raise ValueError("Missing row")
        for r, (v, row) in enumerate(zip(raw[name], rows, strict=True)):
            n = len(row["chains"])
            if (
                not isinstance(v, list)
                or len(v) != width(name, n)
                or any(type(x) is not float for x in v)
            ):
                raise ValueError("Unexpected score count or type")
            with np.errstate(over="ignore"):
                z = np.asarray(v, dtype=np.float32)
            if not np.isfinite(z).all() or not np.array_equal(z, np.asarray(v, dtype=np.float64)):
                raise ValueError("Scores must be exact finite float32 values")
            if name in t.TESTERS:
                result[r] = z
            else:
                result[r, :n] = z[:n]
                if name == "base":
                    result[r, a.WIDTH :] = z[n:]
        out[name] = result
    return out


def decode(raw, rows, view):
    if view not in t.VIEWS:
        raise ValueError("Wrong view")
    data = expand(raw, rows)
    total = sum(len(v) for player in raw.values() for v in player)
    design, test, ties, attacks = {}, {}, {}, {}
    for player in PLAYERS:
        z = data[player]
        if player in t.TESTERS:
            shift = a.test_logits(z, data["base"][:, a.WIDTH :])
            ties[player] = int(((shift == shift.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum())
            test[player] = shift.argmax(axis=1).tolist()
            attacks[player] = np.exp(np.stack([a.logsoftmax(x) for x in shift]))
        else:
            actions = []
            tied = 0
            for row, x in zip(rows, z, strict=True):
                values = a.joint(x[: len(row["chains"])], row["pairs"], view == "reverse")
                tied += int((values == values.max()).sum() > 1)
                actions.append(int(values.argmax()))
            design[player] = actions
            ties[player] = tied
    return dict(designers=design, testers=test), dict(readouts=total, tied=ties), attacks


def commit(data, rows, controls):
    if set(data) != set(t.VIEWS):
        raise ValueError("Need both presentations")
    answers = {"controls": controls}
    detail, attacks = {}, {}
    for view in t.VIEWS:
        answers[view], detail[view], attacks[view] = decode(data[view], rows, view)
    agenda = t.deployed(answers, rows)
    same = {}
    for name in PLAYERS:
        group = "testers" if name in t.TESTERS else "designers"
        first, last = (answers[v][group][name] for v in t.VIEWS)
        same[name] = sum(i == j for i, j in zip(first, last, strict=True))
    stats = dict(
        submitted=len(rows) * len(PLAYERS) * len(t.VIEWS),
        views=detail,
        scores=sum(x["readouts"] for x in detail.values()),
        same=same,
        direct_rebuilds=sum(map(len, agenda)),
        agenda=api.fingerprint(agenda),
    )
    return dict(answers=answers, diagnostics=stats), attacks


def from_training(data, rows, train, gains):
    slope, controls = a.controls(train, gains, rows)
    result, attacks = commit(data, rows, controls)
    return dict(
        linear=slope, ids=[row["id"] for row in rows], payload=api.fingerprint(data), **result
    ), attacks


def verify(note, raw, rows):
    ids = [r["id"] for r in rows]
    predicted, attacks = commit(raw, rows, note["answers"]["controls"])
    if (
        note["ids"] != ids
        or note["payload"] != api.fingerprint(raw)
        or any(api.canonical(note[k]) != api.canonical(v) for k, v in predicted.items())
        or note["protocol"] != api.SPEC
        or note["version"] != "exchange-choices-1"
    ):
        raise ValueError("Different readouts or choices")
    return attacks
