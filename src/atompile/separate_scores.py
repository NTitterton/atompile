"""Compare ordinary and separate marker attention on the same shuffled test gears."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import separate_choices as voting
from . import shuffled_scores as prior
from .fetch import digest

s, p, d = voting.study, voting.p, voting.d
N, UNIT = s.M, s.SCALE
original = prior.original
VERSION = "separate-scores-1"


def source():
    return {
        **prior.source(),
        **{m.__name__: digest(Path(m.__file__)) for m in (voting, s)},
        __name__: digest(Path(__file__)),
    }


def interval(questions, delta, cfg):
    if (
        delta.dtype != np.int64
        or delta.shape != (N,)
        or (delta > UNIT).any()
        or (delta < -UNIT).any()
        or len(set(questions)) != N
        or [d.holes(q) for q in questions] != [k for k in d.PAIRS for _ in range(4)]
        or cfg["seed"] != 270102601
        or cfg["draws"] != 20000
        or cfg["ranks"] != [500, 19501]
    ):
        raise ValueError("Use bounded paired credits and complete question groups")
    gen = np.random.default_rng(cfg["seed"])
    data = np.empty(cfg["draws"], np.int64)
    locations = np.arange(120) * 4
    for first in range(0, len(data), 250):
        batch = data[first : first + 250]
        ids = gen.integers(4, size=(len(batch), 120, 4), dtype=np.int64)
        batch[:] = delta[locations[None, :, None] + ids].sum((1, 2))
    ordered = np.sort(data)
    a, b = [int(ordered[i - 1]) for i in cfg["ranks"]]
    divisor = UNIT * N
    total = int(delta.sum())
    return dict(
        seed=cfg["seed"],
        draws=len(data),
        ranks=cfg["ranks"],
        divisor=divisor,
        sha256=hashlib.sha256(data.astype("<i8").tobytes()).hexdigest(),
        limits=[a, b],
        interval=[a / divisor, b / divisor],
        net=total,
        mean=total / divisor,
        higher=int((delta > 0).sum()),
        equal=int((delta == 0).sum()),
        lower=int((delta < 0).sum()),
        benefit=total > 0 and a > 0,
    )


def stability(x, y, role, view):
    """Count physical continuity and positional continuity with either role's mapping."""
    r = p.ROLES.index(role)
    row = np.arange(N)
    a, b = original.vector(x), original.vector(y)
    first = np.argsort(s.indices("test", "shuffled")[:, r], axis=1)[row, a]
    second = np.argsort(s.indices("test", view)[:, r], axis=1)[row, b]
    return dict(
        answer=int((a == b).sum()),
        position=int((first == second).sum()),
        neither=int(((first != second) & (a != b)).sum()),
        changed=int((a != b).sum()),
    )


def compare(forms, new, old, games, counts, model):
    cfg = s.settings()["primary"]
    baseline = prior.compare(forms, old, games, counts, model)
    if (
        cfg["role"] != "designer"
        or cfg["view"] != "shuffled"
        or cfg["phase"] != "league"
        or cfg["control"] != "mixed"
        or set(new) != set(s.VIEWS)
    ):
        raise ValueError("Wrong question, role or control arm")
    results = {}
    retention = {}
    for view in s.VIEWS:
        choices = new[view]
        if set(choices) != set(p.ROLES) or any(
            set(k) != set(voting.TEAMS) for k in choices.values()
        ):
            raise ValueError("Missing roles or choices")
        results[view] = {
            k: original.performance(choices["designer"][k], choices["inspector"][k], games, counts)
            for k in voting.TEAMS
        }
        if view != "shuffled":
            retention[view] = {
                r: {
                    k: stability(new["shuffled"][r][k], choices[r][k], r, view)
                    for k in voting.TEAMS
                }
                for r in p.ROLES
            }
    credit = games.sum(2)
    row = np.arange(N)

    def difference(left, right, view):
        before = baseline["views"][view][left]
        after = results[view][right]
        former = old[view]["designer"][left]
        now = new[view]["designer"][right]
        delta = credit[row, now] - credit[row, former]
        if delta.sum() != after["credit"] - before["credit"]:
            raise ValueError("Changed score difference")
        changes = {
            k: after[k] - before[k]
            for k in ("credit", "robust", "optimal", "team_total", "uniform_total")
        }
        return dict(
            **changes,
            same=int((np.asarray(former) == now).sum()),
            same_opening=int(
                (np.asarray(old[view]["inspector"][left]) == new[view]["inspector"][right]).sum()
            ),
            gains=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            mean=changes["credit"] / (N * UNIT),
        )

    matched = {
        v: {k: difference("base" if k == "base" else "mixed-" + k, k, v) for k in voting.TEAMS}
        for v in s.original.VIEWS
    }
    label = cfg["view"]
    a = old[label]["designer"]["mixed-league"]
    b = new[label]["designer"]["league"]
    delta = credit[row, b] - credit[row, a]
    change = matched[label]["league"]
    primary = interval(forms, delta, cfg)
    primary.update(robust=change["robust"], same=change["same"])
    controls = {k: baseline[k] for k in ("controls", "indices")}
    current = results[label]
    within = {}
    for k in ("supervised", "fixed"):
        shift = credit[row, b] - credit[row, new[label]["designer"][k]]
        within[k] = dict(
            net=int(shift.sum()),
            mean=int(shift.sum()) / (N * UNIT),
            robust=current["league"]["robust"] - current[k]["robust"],
            higher=int((shift > 0).sum()),
            lower=int((shift < 0).sum()),
            same=int((np.asarray(new[label]["designer"][k]) == b).sum()),
        )
    return dict(
        primary=primary,
        paired=delta.tolist(),
        views=results,
        matched=matched,
        ordinary=baseline["views"],
        retention=retention,
        within=within,
        **controls,
    )


def grade(pin, simulation, reference):
    answers = voting.locked(pin)
    cfg = s.original.settings()["sources"]
    earlier = prior.voting.locked(reference)
    if (
        earlier["plan"] != answers["plan"]
        or earlier["job"]["fit"] != s.settings()["sources"][str(s.original.FIT)]
    ):
        raise ValueError("Different training comparison or drawings")
    report, forms, records = prior.read(simulation, reference, earlier)
    practice, _, _ = s.task.locked(cfg[str(p.TASKS)])
    games = s.task.matrix(forms, records)
    counts = np.asarray(
        [[records[w].robust.bit_count() for w in d.choices(q)] for q in forms], np.int64
    )
    if (
        int(games.sum()) != report["summary"]["credit"]
        or int(counts.sum()) != report["summary"]["robust"]
    ):
        raise ValueError("Mismatched wheel credits")
    result = compare(
        forms, answers["choices"], earlier["choices"], games, counts, practice["model"]
    )
    for role in p.ROLES:
        for name in voting.TEAMS:
            if (
                result["retention"]["reversed"][role][name]["changed"]
                != answers["reversal"]["decisions"][role][name]["changed"]
            ):
                raise ValueError("Different restored decisions")
    return dict(
        version=VERSION,
        protocol=s.PIN,
        source=source(),
        plan=answers["plan"],
        simulation=simulation,
        choices=pin,
        reference=reference,
        **result,
    )
