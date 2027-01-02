"""Compare shuffled and unshuffled lists of actions on the same physical wheel.

A row index always refers to a drawing. Marker indices are local to a view,
physical actions and openings are shared across all presentations of a row.
"""

from __future__ import annotations

import numpy as np

from . import five_brakes as prior
from . import shuffled_choices as ballot
from . import shuffled_scores as tally

r, p, d = ballot.study, ballot.p, ballot.d
scores, joined = prior.scores, prior.joined
NAME = "cut-permutations"
DIRECTORY = joined.root(NAME)
SIZE = dict(r.ROWS)
VIEWS = {"train": r.VIEWS[:2], "test": r.VIEWS}
PLANS = dict(
    rules="rules-five-brake-design",
    encoding="rules-brake-players",
    service="rules-five-loads",
    limits="rules-cut-loads",
    recipe="tooth-recipe",
    protocol="rules-shuffled-cuts",
    controls="brake-controls",
    plan="brake-drawings",
    training="brake-training",
    tasks="brake-tasks",
    parent="brake-fit",
    original="brake-tokens",
    neighbors="rules-three-neighbors",
    previous="three-neighbors-plan",
    steps="rules-reward-steps",
    other="reward-questions",
    questions="shuffled-cuts",
    inputs="shuffled-inputs",
    fit="shuffled-fit",
    answers="shuffled-choices",
    fields="shuffled-gears",
    results="shuffled-scores",
)


def sizes():
    return dict(
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        starts=dict(settings=128),
        plans=dict(settings=len(PLANS)),
        questions={k: n * len(VIEWS[k]) for k, n in SIZE.items()},
        games=dict(SIZE),
        trials=dict(test=r.M * tally.WIDTH + 1),
        readouts=dict(test=r.M * len(r.VIEWS) * len(ballot.PLAYERS)),
        moves=dict(test=r.M * len(r.VIEWS) * len(ballot.TEAMS) * len(p.ROLES)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Cut Permutations manifest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != sizes():
        raise ValueError("Different game inventory")
    return db


def ident(split, i):
    if split not in SIZE or type(i) is not int or not 0 <= i < SIZE[split]:
        raise ValueError("Unknown drawing")
    return f"perm-{split}-{i:04d}"


def bindings(split):
    if split not in SIZE:
        raise ValueError("Choose train or test")
    for view in VIEWS[split]:
        pairs = (
            ((r.IDENTITY, r.IDENTITY),) * SIZE[split]
            if view == "standard"
            else r.orders(split, view)
        )
        for i, (cuts, openings) in enumerate(pairs):
            yield view, i, cuts, openings


def question(split, view, i, drawing, encoding, pair):
    x, y = d.holes(drawing)
    prompt, markers = r.render(drawing, encoding, pair)
    if view not in VIEWS[split]:
        raise ValueError("Unknown view")
    return dict(
        id=ident(split, i),
        view=view,
        drawing=drawing,
        x=x,
        y=y,
        designer=prior.prompt.instructions(drawing),
        inspector=prior.prompt.instructions(drawing, True),
        prompt=prompt,
        markers=markers,
        cuts=list(pair[0]),
        openings=list(pair[1]),
    )


def questions(db, split="test", view="shuffled"):
    """Select one presentation using only its prompt table."""
    if split not in SIZE or view not in VIEWS[split]:
        raise ValueError("Unknown view")
    for (kind, i, cuts, openings), row in zip(
        bindings(split), joined.rows(db, "questions", split), strict=True
    ):
        if (row["id"], row["view"]) != (ident(split, i), kind) or r.validate(
            (tuple(row["cuts"]), tuple(row["openings"]))
        ) != (cuts, openings):
            raise ValueError("Different drawing order or option identities")
        if kind == view:
            if (
                d.holes(row["drawing"]) != (row["x"], row["y"])
                or not row["prompt"]
                or len(row["markers"]) != 16
                or len(set(row["markers"])) != 16
            ):
                raise ValueError("Changed prompt or marker count")
            yield row


def payoff(split, i, drawing, records):
    row = prior.payoff(split, i, drawing, records)
    return {**row, "id": ident(split, i)}


def games(db, split="train"):
    """Games are in physical order and shared across views."""
    if split not in SIZE:
        raise ValueError("Choose train or test")
    for i, row in zip(range(SIZE[split]), joined.rows(db, "games", split), strict=True):
        if row["id"] != ident(split, i):
            raise ValueError("Wrong game")
        yield prior.Game(
            row["id"], row["drawing"], tuple(map(tuple, row["openings"])), tuple(row["robust"])
        )


def play(game, row, cut_marker, opening_marker):
    """Play two displayed positions on the corresponding drawing."""
    if (row["id"], row["drawing"]) != (game.id, game.drawing) or any(
        type(x) is not int or not 0 <= x < 16 for x in (cut_marker, opening_marker)
    ):
        raise ValueError("Choose two marker positions for the same drawing")
    cuts, openings = r.validate((tuple(row["cuts"]), tuple(row["openings"])))
    return game.play(d.ACTIONS[cuts[cut_marker]], openings[opening_marker])


def trials(db):
    """Read all 7,680 test outcomes plus the separate Uniform check."""
    previous = None
    for _, row in zip(range(1 + r.M * 16), joined.rows(db, "trials", "test"), strict=True):
        word = row["drawing"]
        if previous is not None and previous >= word:
            raise ValueError("Duplicate or shuffled test wheel")
        previous = word
        yield word, prior.recover(row)


def readout(values):
    n = SIZE["test"] * len(r.VIEWS)
    if set(values) != set(ballot.PLAYERS) or any(
        a.shape != (n, 32)
        or a.dtype != np.float32
        or not np.isfinite(a).all()
        or np.max(np.abs(a)) > 1e4
        for a in values.values()
    ):
        raise ValueError("Expected 16 digit pairs per model and prompt")
    for j, (view, i, _, _) in enumerate(bindings("test")):
        for k in ballot.PLAYERS:
            yield dict(id=ident("test", i), view=view, player=k, logits=values[k][j].tolist())


def recover_readout(db):
    n = SIZE["test"] * len(r.VIEWS)
    out = {k: np.empty((n, 32), np.float32) for k in ballot.PLAYERS}
    ids = (
        (j, view, i, k)
        for j, (view, i, _, _) in enumerate(bindings("test"))
        for k in ballot.PLAYERS
    )
    for (j, view, i, k), row in zip(ids, joined.rows(db, "readouts", "test"), strict=True):
        data = row["logits"]
        if (
            (row["player"], row["view"], row["id"]) != (k, view, ident("test", i))
            or type(data) is not list
            or len(data) != 32
            or any(type(v) is not float or not -1e4 <= v <= 1e4 for v in data)
        ):
            raise ValueError("Changed order or digit scores")
        out[k][j] = data
        if data != out[k][j].tolist():
            raise ValueError("Expected exact binary32 scores")
    return out


def moves(choices):
    for view, i, cuts, openings in bindings("test"):
        for role, order in zip(p.ROLES, (cuts, openings), strict=True):
            for player in ballot.TEAMS:
                action = choices[view][role][player][i]
                if type(action) is not int or action not in order:
                    raise ValueError("Unknown physical action")
                yield dict(
                    id=ident("test", i),
                    view=view,
                    role=role,
                    player=player,
                    marker=order.index(action),
                    physical=action,
                    answer=d.ACTIONS[action] if role == "designer" else f"{action:02d}",
                )


def replay(db):
    """Recover both practice lists, the decisions and the paired statistics."""
    from . import permutation_replay

    return permutation_replay.run(db)
