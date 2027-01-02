"""Two matched descriptions per wheel, shared practice games and partial fine trials.

The two descriptions always share a drawing, cut vocabulary and payoff table.
The second flanks at each hole are visible or replaced by 99. The original
rim is shown in both. Only the actual submitted test gears were simulated.
"""

from __future__ import annotations

import numpy as np

from . import outer_choices as ballot
from . import outer_scores as tally
from . import reward_pairs as source

o, d, p = ballot.o, ballot.d, ballot.p
r, prior, joined = source.r, source.prior, source.joined
NAME = "cut-contexts"
DIRECTORY = joined.root(NAME)
VIEWS = o.VIEWS
SIZE = dict(train=p.TRAIN, test=p.TEST)
UNIT = tally.CREDIT
PLANS = {
    **source.PLANS,
    "original_tokens": "brake-tokens",
    "original_scores": "brake-results",
    "old_matches": "matched-cuts",
    "old_plan": "fine-cuts-choices",
    "old_protocol": "rules-fine-cuts",
    "condition": "fine-cuts",
    "outer": "rules-outer-pairs",
    "tokens": "outer-inputs",
    "paired": "outer-training",
    "votes": "outer-choices",
    "union": "outer-trials",
    "comparison": "outer-scores",
}


def sizes(n):
    if type(n) is not int or not r.M <= n <= r.M * len(tally.METHODS):
        raise ValueError("Unexpected number of test submissions")
    return dict(
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        starts=dict(settings=128),
        plans=dict(settings=len(PLANS)),
        questions={k: 2 * v for k, v in SIZE.items()},
        games=dict(train=p.TRAIN),
        trials=dict(test=2 * (n + 1)),
        readouts=dict(test=2 * r.M * len(ballot.PLAYERS)),
        moves=dict(test=r.M * len(tally.METHODS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Cut Contexts manifest")
    db = joined.Snapshot(root, sha256=sha256)
    n = db.counts.get("trials", {}).get("test", 0)
    if db.counts != sizes(n // 2 - 1):
        raise ValueError("Different game inventory")
    return db


def ident(split, i):
    # Cross-edition join keys refer to the same physical questions.
    if split == "train":
        return prior.prompt.ident(split, i)
    if split == "test":
        return source.ident(split, i)
    raise ValueError("Unknown split")


def question(split, i, drawing, encoding, view):
    x, y = d.holes(drawing)
    text, markers = o.question(drawing, encoding, view)
    extra = (
        " Use 20 fs for the practice game."
        if split == "train"
        else (
            " Require success at both 5 and 1.25 fs. Average both credits on success."
            " A start failing either check earns zero."
        )
    )
    return dict(
        id=ident(split, i),
        view=view,
        drawing=drawing,
        x=x,
        y=y,
        designer=prior.prompt.instructions(drawing) + extra,
        prompt=text,
        markers=markers,
    )


def paired_questions(db, split="test"):
    """Read both prompt variants together without opening a scoring table."""
    if split not in SIZE:
        raise ValueError("Expected train or test")
    it = iter(joined.rows(db, "questions", split))
    for i in range(SIZE[split]):
        pair = {view: next(it, None) for view in VIEWS}
        for view, row in pair.items():
            if (
                row is None
                or (row["id"], row["view"]) != (ident(split, i), view)
                or d.holes(row["drawing"]) != (row["x"], row["y"])
                or any(not isinstance(row[k], str) or not row[k] for k in ("designer", "prompt"))
                or len(row["markers"]) != 16
                or len(set(row["markers"])) != 16
            ):
                raise ValueError("Changed view, sites or marker inventory")
        a, b = pair.values()
        if a | dict(view="visible", markers=b["markers"]) != b:
            raise ValueError("Views refer to different questions")
        if any(left == right for left, right in zip(a["markers"], b["markers"], strict=True)):
            raise ValueError("Both views must differ at every marker")
        yield pair
    if next(it, None) is not None:
        raise ValueError("Extra questions")


def questions(db, split="test", *, view="visible"):
    if view not in VIEWS:
        raise ValueError("Unknown view")
    for pair in paired_questions(db, split):
        yield pair[view]


def games(db):
    """One game per practice drawing. Action and opening order are identical."""
    yield from prior.games(db, "train")


def trials(db):
    """Test measurements at both fine steps, including the unchanged control."""
    yield from source.trials(db, "test")


def readout(view, values):
    if (
        view not in VIEWS
        or set(values) != set(ballot.PLAYERS)
        or any(
            a.shape != (p.TEST, 32)
            or a.dtype != np.float32
            or not np.isfinite(a).all()
            or np.max(np.abs(a)) > 1e4
            for a in values.values()
        )
    ):
        raise ValueError("Expected both digit scores at each marker")
    for i in range(p.TEST):
        for k in ballot.PLAYERS:
            yield dict(id=ident("test", i), player=k, view=view, logits=values[k][i].tolist())


def recover_readout(db):
    scores = {v: {k: np.empty((p.TEST, 32), np.float32) for k in ballot.PLAYERS} for v in VIEWS}
    expected = ((v, i, k) for v in VIEWS for i in range(p.TEST) for k in ballot.PLAYERS)
    for (v, i, k), row in zip(expected, joined.rows(db, "readouts", "test"), strict=True):
        data = row["logits"]
        if (
            (row["id"], row["player"], row["view"]) != (ident("test", i), k, v)
            or type(data) is not list
            or len(data) != 32
            or any(type(x) is not float or not -1e4 <= x <= 1e4 for x in data)
        ):
            raise ValueError("Wrong player, view, digit scores or order")
        scores[v][k][i] = data
        if scores[v][k][i].tolist() != data:
            raise ValueError("Expected exact binary32")
    return scores


def moves(docs):
    votes, union = docs["votes"], docs["union"]
    for i in range(r.M):
        for key in tally.METHODS:
            code = union["choices"][key][i]
            dist = votes["policies"][key][i] if key in o.POLICIES else []
            if code not in d.ACTIONS or (
                key in o.POLICIES
                and (
                    len(dist) != 16
                    or any(type(x) is not int or not 0 <= x <= p.SCALE for x in dist)
                    or abs(sum(dist) - p.SCALE) > 8
                    or d.ACTIONS[dist.index(max(dist))] != code
                )
            ):
                raise ValueError("Inconsistent answer or reported probability")
            yield dict(id=ident("test", i), player=key, answer=code, probabilities=dist)


def replay(db):
    """Check both prompts, practice games, probabilities and held-out scores."""
    from . import context_replay

    return context_replay.run(db)
