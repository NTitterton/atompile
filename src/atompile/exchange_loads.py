"""Recover player votes and responses to the same forces before and after an exchange."""

from __future__ import annotations

import json
import re

from . import exchange_tables as menus
from . import flexible_exchange as game
from . import rim_responses as rim
from .shim_results import rows
from .snapshot import Snapshot

NAME = "exchange-loads"
DIRECTORY = menus.tables.DEFAULT / NAME
STUDY = "direct"
N = 6
SLOTS = N * len(game.METHODS)


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = menus.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Need a trusted Exchange Loads manifest")
    db = Snapshot(root, sha256=sha256)
    n = db.counts.get("trials", {}).get(STUDY, 0)
    points = db.counts.get("readings", {}).get(STUDY, 0)
    expected = dict(
        rotors=dict(geometry=3),
        games=dict(test=N),
        decisions=dict(test=N),
        coefficients=dict(train=1),
        nominations=dict(test=SLOTS),
        edits=dict(test=n - N),
        rules=dict(settings=1),
        trials={STUDY: n},
        readings={STUDY: points},
        states={STUDY: points},
    )
    if not (2 * N <= n <= N + SLOTS and N * 17 <= points <= n * 17 and expected == db.counts):
        raise ValueError("Unexpected Exchange Loads coverage")
    return db


def trials(db):
    """One parent per case and one trial per distinct nominated drawing."""
    saved = 0
    seen = set()
    for row in rows(db, "trials", STUDY):
        if (
            row["id"] in seen
            or row["study"] != STUDY
            or row["offset"] != saved
            or type(row["offset"]) is not int
            or row["planned"] != 17
        ):
            raise ValueError("Missing, duplicate or misaligned trial")
        saved += len(rim.selected(row))
        seen.add(row["id"])
        yield row
    if saved != db.counts["readings"][STUDY] or len(seen) != db.counts["trials"][STUDY]:
        raise ValueError("Incomplete endpoints")


def recover(db):
    """Read only games, decisions and coefficients to reproduce the six nominations."""
    parents = list(rows(db, "games", "test"))
    if len({v["id"] for v in parents}) != len(parents) or len(parents) != N:
        raise ValueError("Unexpected parent list")
    for p in parents:
        menus.validate(p, "test")
    cases, note, raw, _ = menus.recover(
        parents, rows(db, "decisions", "test"), menus.coefficients(db)
    )
    nominations = []
    for i, (_, r) in enumerate(cases):
        chosen = game.choose(r, i, note, raw)
        for k in game.METHODS:
            move = chosen["moves"][k]
            vote = chosen["votes"].get(k)
            nominations.append(
                dict(
                    id=r["id"],
                    method=k,
                    move=move,
                    trial=f"{i}-{move:04d}",
                    nominations=vote["nominations"] if vote else [move],
                    votes=vote["votes"] if vote else 1,
                    summed_logits=vote["summed_logits"] if vote else None,
                )
            )
    if len(nominations) != SLOTS:
        raise ValueError("Expected one answer per player and parent")
    return parents, nominations


def partial_states(trial, edit):
    """Read the available prefix if the loading procedure stopped without a grade."""
    n = trial["sites"]
    tags = ["zero", *(f"{j}.{v}" for j in trial["arcs"] for v in game.flex.LOADS[1:])]
    parts = edit["partial"]
    if (
        trial["id"] != edit["trial"]
        or len(parts) >= len(tags)
        or (parts and trial["failure"] is None)
        or len(parts) != len(edit["prefix_sha256"])
    ):
        raise ValueError("Inconsistent stop or partial run")
    for i, v in enumerate(parts):
        if v["step"] != tags[i] or v["state_sha256"] != edit["prefix_sha256"][i]:
            raise ValueError("Changed partial inventory")
        yield tags[i], rim.e.gear_states.array(n, v["data"], v["state_sha256"])


def measurement(trial, records):
    """Restore the locked zero, the signed displacements and all release tests."""
    data = rim.readings(trial, records)
    if trial["failure"] is not None:
        return None, None
    zero = data["zero"]["record"]
    result, off = {}, {}
    stops = json.loads(trial["stops_json"])
    for sector in trial["arcs"]:
        ordered = []
        for torque in game.flex.LOADS[1:]:
            tag = f"{sector}.{torque}"
            ordered.append(data[tag]["record"])
            key = tag + ".off"
            off[tag] = (
                data[key] if key in data else dict(failure=stops[key], record=None, audit=None)
            )
        result[str(sector)] = dict(rows=ordered)
    return dict(zero=zero, arcs=result), off


def original(values, releases, limits):
    if values is None or releases is None:
        raise ValueError("Missing baseline")
    anchor = {
        j: game.flex.stiffness([values["zero"], *v["rows"]], limits)
        for j, v in values["arcs"].items()
    }
    returned = [game.returns.decision(z, limits)["passes"][1] for z in releases.values()]
    if len(returned) != 8:
        raise ValueError("Incomplete return checks")
    return anchor, all(returned)


def tag_check(parent, trial, changes=None):
    expected = parent["body_carbons"]
    if changes is not None:
        inv = menus.inventory(parent)
        k = changes["move"]
        expected = game.game.edit(inv, k, expected)
        if (
            game.game.exchange(inv, k) != (tuple(changes["remove"]), tuple(changes["fill"]))
            or changes["id"] != parent["id"]
            or changes["trial"] != trial["id"]
        ):
            raise ValueError("Different exchange")
    if (
        trial["pair_mDa"] != parent["pair_mDa"]
        or trial["sites"] != sum(parent["counts"][:2])
        or expected != trial["body_carbons"]
        or menus.sector_tables.apply(trial) != expected
    ):
        raise ValueError("Changed mass or carbon list")


def grade(db):
    """Recompute all proposals and binary outcomes without rerunning the force solver."""
    (cfg,) = rows(db, "rules", "settings")
    terms = json.loads(cfg["limits_json"])
    if set(terms) != set(rim.e.ARC_LIMITS):
        raise ValueError("Unexpected load limits")
    limits = {k: terms[k] for k in rim.e.ARC_LIMITS}
    parents, ballot = recover(db)
    if ballot != list(rows(db, "nominations", "test")):
        raise ValueError("Different votes from saved player scores")
    entries = {q["id"]: q for q in trials(db)}
    edits = {v["trial"]: v for v in rows(db, "edits", "test")}
    if len(edits) != db.counts["edits"]["test"]:
        raise ValueError("Duplicate changed gear")

    def load(rec):
        return measurement(rec, list(rim.e.subset(db, "readings", rec)))

    evaluated = {}
    sheets = []
    baseline = []
    for i, parent in enumerate(parents):
        before = entries.pop(parent["id"] + ".parent")
        tag_check(parent, before)
        anchor, good = original(*load(before), limits)
        baseline.append(good)
        sheet = {}
        for k in ballot[i * len(game.METHODS) : (i + 1) * len(game.METHODS)]:
            code = k["trial"]
            if k["id"] != parent["id"]:
                raise ValueError("Unexpected decision order")
            if code not in evaluated:
                edit = edits.pop(code)
                child = entries.pop(code)
                tag_check(parent, child, edit)
                if edit["move"] != k["move"] or child["arcs"] != before["arcs"]:
                    raise ValueError("Swapped action or applied load")
                list(partial_states(child, edit))
                evaluated[code] = game.decision(
                    anchor, before["arcs"], *load(child), limits, edit["spring_ppm"]
                )
            sheet[k["method"]] = evaluated[code]
        sheets.append(sheet)
    if entries or edits:
        raise ValueError("Unexpected trials")
    return dict(drawings=evaluated, **game.summary(sheets, baseline))


def points(db, trial, *, stock=None):
    """Check the loading and unloading fields and yield points in dependency order."""
    yield from rim.points(db, trial, stock=stock)
