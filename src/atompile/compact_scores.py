"""Use all 7,680 previously measured completions after freezing compact decisions."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import compact_choices as votes
from . import separate_scores as previous
from .fetch import digest

d, s, p = votes.d, votes.s, votes.p
old = previous.prior
N, UNIT = previous.N, previous.UNIT
VERSION = "compact-scores-1"


def source():
    return {
        **previous.source(),
        votes.__name__: digest(Path(votes.__file__)),
        __name__: digest(Path(__file__)),
    }


def contrast(forms, old_choices, choices, credit, counts):
    if any(x.shape != (N, p.COLS) or x.dtype != np.int64 for x in (credit, counts)) or (
        np.min(credit) < 0 or np.max(credit) > UNIT or np.min(counts) < 0 or np.max(counts) > 128
    ):
        raise ValueError("Use all sixteen measured options on every drawing")
    index = np.arange(N)
    matched = {}
    for view in s.VIEWS:
        before = old_choices[view]
        after = choices[view]
        matched[view] = {}
        for team in votes.previous.TEAMS:

            def pair(side, team=team, before=before, after=after):
                return tuple(previous.original.vector(q[side][team]) for q in (before, after))

            x, y = pair("designer")
            a, b = pair("inspector")
            delta = credit[index, y] - credit[index, x]
            result = dict(
                same=int((x == y).sum()),
                same_opening=int((a == b).sum()),
                net=int(delta.sum()),
                mean=int(delta.sum()) / (N * UNIT),
                robust=int((counts[index, y] - counts[index, x]).sum()),
                gains=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
            )
            if (view, team) == ("shuffled", "league"):
                paired = delta
            matched[view][team] = result
    test = previous.interval(forms, paired, s.settings()["primary"])
    return dict(work=test, paired=paired.tolist(), matched=matched)


def compare(forms, reference, masked, compact, games, counts, model):
    a = previous.compare(forms, masked, reference, games, counts, model)
    b = previous.compare(forms, compact, reference, games, counts, model)
    if any(d.encode(a[k]) != d.encode(b[k]) for k in ("controls", "indices", "ordinary")):
        raise ValueError("Changed local or ordinary reference grades")
    result = contrast(forms, masked, compact, games.sum(2), counts)
    for view, table in result["matched"].items():
        for name, entry in table.items():
            x, y = [z["views"][view][name] for z in (a, b)]
            if (
                entry["net"] != y["credit"] - x["credit"]
                or entry["robust"] != y["robust"] - x["robust"]
            ):
                raise ValueError("Wrong paired sums across layouts")
    if result["paired"] != [v - u for u, v in zip(a["paired"], b["paired"], strict=True)]:
        raise ValueError("Direct and reference-adjusted differences disagree")
    return result, a, b


def grade(pin):
    controls = votes.settings(grading=True)["grading"]
    candidate = votes.locked(pin)
    prior = controls[str(s.RESULT)]
    archived = d.read(s.RESULT, prior)
    simulation, ref, before = (controls[str(path)] for path in (s.GEARS, s.original.PRED, s.PRED))
    masked = votes.previous.locked(before)
    ordinary = old.voting.locked(ref)
    if (
        candidate["plan"] != masked["plan"]
        or ordinary["plan"] != masked["plan"]
        or candidate["job"]["fit"] != masked["job"]["fit"]
        or candidate["job"]["weights"] != masked["job"]["weights"]
        or ordinary["job"]["fit"] != s.settings()["sources"][str(s.original.FIT)]
    ):
        raise ValueError("Changed questions, weights or reference")
    report, forms, records = old.read(simulation, ref, ordinary)
    cfg = s.original.settings()["sources"]
    practice, _, _ = s.task.locked(cfg[str(p.TASKS)])
    games = s.task.matrix(forms, records)
    counts = np.asarray(
        [[records[w].robust.bit_count() for w in d.choices(q)] for q in forms], np.int64
    )
    if (
        int(games.sum()) != report["summary"]["credit"]
        or int(counts.sum()) != report["summary"]["robust"]
    ):
        raise ValueError("Mismatched simulations")
    effect, a, b = compare(
        forms,
        ordinary["choices"],
        masked["choices"],
        candidate["choices"],
        games,
        counts,
        practice["model"],
    )
    expected = dict(
        version=previous.VERSION,
        protocol=s.PIN,
        source=previous.source(),
        plan=masked["plan"],
        simulation=simulation,
        choices=before,
        reference=ref,
        **a,
    )
    if d.encode(expected) != d.encode(archived):
        raise ValueError("The complete previous score report must reproduce")
    for role in p.ROLES:
        for name in votes.previous.TEAMS:
            if (
                b["retention"]["reversed"][role][name]["changed"]
                != candidate["reversal"]["decisions"][role][name]["changed"]
            ):
                raise ValueError("Different changes under reversal")
    return dict(
        version=VERSION,
        protocol=votes.PIN,
        source=source(),
        plan=candidate["plan"],
        prior=prior,
        choices=pin,
        simulation=simulation,
        primary=candidate["primary"],
        compact=b,
        masked=a["views"],
        **effect,
    )
