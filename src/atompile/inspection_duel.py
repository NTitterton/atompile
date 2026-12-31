"""Propose a single gear edit and one inspection for each of its 48 alternatives.

A request contains only the drawing and its original starts. In the shifted
control the network sees a different launch report. Eligibility and the
statistical estimates always use the original.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import gear_inspections as m

p, g, c, dev = m.p, m.g, m.c, m.dev
model, r, a = dev.model, p.r, c.a
POLICIES = ("base", *p.PHASES)
SEEDS = p.SEEDS
SHAPE = (256, 3, m.T)


@dataclass(frozen=True)
class Priors:
    """Only integer geometry coefficients and historical transition counts."""

    geometry: model.Prior
    rates: r.Rates

    def marks(self):
        return dict(
            seen=dev.mark(self.rates.seen),
            changes=dev.mark(self.rates.flipped),
            geometry=dev.mark(np.asarray(self.geometry.weights, dtype=np.int64)),
        )

    def pack(self):
        if self.geometry.offsets != model.LOCAL:
            raise ValueError("Use the historical local geometry")
        return dict(
            geometry=list(self.geometry.weights),
            seen=c.packed(self.rates.seen.astype("<i8", copy=False)),
            changes=c.packed(self.rates.flipped.astype("<i8", copy=False)),
        )

    @classmethod
    def unpack(cls, data, receipt):
        def array(k):
            return c.unpacked(data[k], "<i8", SHAPE).astype(np.int64, copy=False)

        if (
            not isinstance(data, dict)
            or set(data) != {"seen", "changes", "geometry"}
            or type(data["geometry"]) is not list
        ):
            raise ValueError("Incomplete inspection parameters")
        out = cls(
            model.Prior(model.LOCAL, tuple(data["geometry"])),
            r.Rates(array("seen"), array("changes")),
        )
        if receipt["protocol"] != p.PIN or out.marks() != receipt["full"]:
            raise ValueError("Changed historical estimates")
        return out

    def scores(self, word, seen):
        local = self.geometry.scores([word])
        return dev.guesses(self.rates, [word], seen, local)


def learn(db):
    """Fit on the training table alone. The drafts used for evaluation never enter."""
    words, states = m.training_data(db)
    lost, gained = r.changes(states)
    geometry, _ = model.solve(words, gained.sum(2) - lost.sum(2), validate=False)
    return Priors(geometry, r.estimate(words, states))


def question(draft, initial, *, shifted=None):
    m.s.number(draft)
    for text in (initial, shifted) if shifted is not None else (initial,):
        if not m.state(text).any():
            raise ValueError("The draft needs a working start")
    return dict(
        draft=draft,
        initial=initial,
        model_input=initial if shifted is None else shifted,
        case="observed" if shifted is None else "shifted",
    )


def original(request):
    if type(request) is not dict or set(request) != {"draft", "initial", "case", "model_input"}:
        raise ValueError("Use only a draft and its original launch report")
    shifted = request["model_input"] if request["case"] == "shifted" else None
    if request != question(request["draft"], request["initial"], shifted=shifted):
        raise ValueError("Changed network input or condition")
    return m.state(request["initial"])[None]


def required(policy, seed):
    if policy not in POLICIES or (
        seed is not None and (type(seed) is not int or seed not in SEEDS or policy == "base")
    ):
        raise ValueError("Use an inspection policy and optional trained seed")
    seeds = () if policy == "base" else SEEDS if seed is None else (seed,)
    return ["base", *(f"{role}-{policy}-{s}" for s in seeds for role in a.ROLES)]


def select(logits, policy, seed):
    return {k: logits[k] for k in required(policy, seed)}


def votes(role, policy, seed, seen, prior, logits):
    base = logits["base"][:, a.parts(m.D if role == "designer" else m.T)]
    legal = seen > 0 if role == "tester" else None
    if policy == "base":
        scores = base if legal is None else np.broadcast_to(base[:, None, :], prior.shape)
    else:
        scores = np.zeros(prior.shape, dtype=np.float64)
        seeds = SEEDS if seed is None else (seed,)
        for s in seeds:
            raw = logits[f"{role}-{policy}-{s}"]
            scores += a.policy(raw, base, prior, legal).log
        scores /= len(seeds)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid inspection scores")
    return c.vote(role, scores, seen)[0]


def describe(request, policy, seed, logits, priors):
    """Return decisions, never simulated outcomes or estimates of physical reliability."""
    seen = original(request)
    draft = request["draft"]
    if set(logits) != set(required(policy, seed)) or any(
        not isinstance(z, np.ndarray)
        or z.dtype != np.float32
        or z.shape != (1, c.WIDTH[name])
        or not np.isfinite(z).all()
        for name, z in logits.items()
    ):
        raise ValueError("Expected a finite float32 row from each required player")
    design, test = priors.scores(draft, seen)
    move = int(votes("designer", policy, seed, seen, design, logits))
    checks = votes("tester", policy, seed, seen, test, logits).tolist()
    tooth, cut = g.action(draft, move)
    start = checks[move]
    opening, condition = divmod(start, len(g.CONDITIONS))
    return dict(
        request=request,
        policy=policy,
        seed=seed,
        designer=dict(move=move, tooth=tooth, cut=cut, edited=g.edits(draft)[1 + move]),
        tester=dict(
            checks=checks,
            check=start,
            opening=opening,
            condition=g.CONDITIONS[condition],
            original=int(seen[0, start]),
        ),
        prior=dict(move=int(design.argmax()), checks=r.top(test, seen)[0].tolist()),
    )


def recorded(db, index=0, policy="league", seed=None, *, case="observed", priors=None):
    """Read the recorded raw scores and recompute both moves without an answer key."""
    required(policy, seed)
    row = m.readout(db, index, case)
    req = question(
        row["draft"], row["seen"], shifted=row["model_input"] if case == "shifted" else None
    )
    if req["model_input"] != row["model_input"]:
        raise ValueError("Changed model observation")
    values = select(row["logits"], policy, seed)
    if priors is None:
        priors = learn(db)
    return dict(index=index, **describe(req, policy, seed, values, priors))
