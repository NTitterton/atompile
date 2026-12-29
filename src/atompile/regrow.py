"""Replayable rules for a 36-evaluation repair of two lightweight gears.

The player only sees a Sectors observation. This module does not need a
checkpoint, a torque calculation or an installation of LAMMPS.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import sector_results as policies
from . import sector_tables as drawings
from . import sectors as game

LETTERS = game.LETTERS
BUDGET = 36
STARTS = ("240317-refresh-434", "240318-once-411")
RULES = ("first", "gain", "net", "ridge", "batch")
MODELS = tuple(x for x in policies.PLAYERS if not x.endswith("-tester"))
ALL = (*MODELS, *RULES)
ERRORS = ("Unrestrained mode", "Unbalanced linear solution")


class Registered(game.Rules):
    """Use the original Sectors ridge coefficients without fitting again."""

    def __init__(self, weights):
        a = np.asarray(weights)
        if a.shape != (26,) or a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError("Expected the registered 26 coefficients")
        self.weights = a.astype(float)


def question(observation):
    return hashlib.sha256(game.prompt(observation).encode()).hexdigest()


def choices(observation, row):
    """Validate a full set of scores. Tester actions never change a design."""
    if set(row) != {"question", "tokens", "logits"} or row["question"] != question(observation):
        raise ValueError("Wrong question")
    game.integer(row["tokens"], 1, 384)
    outputs = row["logits"]
    if set(outputs) != set(policies.PLAYERS):
        raise ValueError("Incomplete score record")
    scores = {}
    for k, v in outputs.items():
        width = 14 if k == "base" else 8 if k.endswith("-tester") else 6
        with np.errstate(over="ignore"):
            z = np.asarray(v, dtype=np.float32)
        if z.shape != (width,) or not np.isfinite(z).all() or z.tolist() != v:
            raise ValueError("Malformed model scores")
        scores[k] = z
    result = {}
    for k in MODELS:
        action = LETTERS[int(scores[k][:6].argmax())]
        decision = dict(letters=action, question=row["question"], tokens=row["tokens"])
        if k.endswith("-league"):
            with np.errstate(over="ignore"):
                delta = scores[k.removesuffix("-league") + "-tester"] - scores["base"][6:]
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite tester difference")
            decision["tester"] = int(delta.argmax())
        result[k] = decision
    return result


def decide(name, obs, rules, row=None):
    """Take all six for the batch baseline, otherwise make exactly one choice."""
    game.validate(obs)
    if name in MODELS:
        if row is None:
            raise ValueError("Missing logits")
        return choices(obs, row)[name]
    if name not in RULES or row is not None:
        raise ValueError("Unexpected policy or score record")
    return dict(letters=LETTERS if name == "batch" else LETTERS[rules.predict(obs)[name]])


def rating(x):
    if type(x) is not float or not math.isfinite(x) or x <= 0 or x != round(x, 7):
        raise ValueError("Expected a positive spring score rounded to seven places")
    return x


def keep(parent, letters, results):
    """Unresolved trials count against the budget. Ties keep the first winner."""
    best = rating(parent)
    accepted = None
    if letters != LETTERS and (
        not isinstance(letters, str) or len(letters) != 1 or letters not in LETTERS
    ):
        raise ValueError("Expected an edit or all six in order")
    for ch, item in zip(letters, results, strict=True):
        if set(item) == {"error"} and item["error"] in ERRORS:
            continue
        if set(item) != {"score_A2"}:
            raise ValueError("Unexpected solver record")
        score = rating(item["score_A2"])
        if score > best:
            best, accepted = score, ch
    return best, accepted


@dataclass
class Trajectory:
    """The full state belongs to the referee. An attempted child cannot recur."""

    start: str
    policy: str
    body: dict
    score: float
    seen: set = field(default_factory=set, init=False)
    steps: list = field(default_factory=list, init=False)
    closed: bool = field(default=False, init=False)

    def __post_init__(self):
        if (
            self.start not in STARTS
            or self.policy not in ALL
            or set(self.body) != {"carbon_sha256", "body_carbons", "pair_mDa", "counts"}
        ):
            raise ValueError("Wrong trajectory")
        drawings.apply(self.body)
        rating(self.score)
        self.seen.add(self.body["carbon_sha256"])

    @property
    def remaining(self):
        return BUDGET + 1 - len(self.seen)

    @property
    def key(self):
        return self.body["carbon_sha256"], tuple(sorted(self.seen))

    def options(self, menu):
        if (
            self.closed
            or self.remaining <= 0
            or menu["carbon_sha256"] != self.body["carbon_sha256"]
            or menu["spring_A2"] != self.score
        ):
            raise ValueError("Wrong parent or closed trajectory")
        if set(menu) != {"carbon_sha256", "spring_A2", "available", "rejections", "options"}:
            raise ValueError("Unexpected menu fields")
        opts = menu["options"]
        reasons = menu["rejections"]
        k = menu["available"]
        if (
            type(k) is not int
            or k < 0
            or not isinstance(reasons, dict)
            or not all(type(n) is int and n > 0 for n in reasons.values())
        ):
            raise ValueError("Invalid counts")
        tried = sum(reasons.values()) + len(opts)
        if len(opts) > 6 or tried > k or (len(opts) < 6 and tried != k):
            raise ValueError("Incomplete menu accounting")
        ids = set()
        for j, opt in enumerate(opts):
            site = opt["carbon_sha256"]
            if site in self.seen or site in ids or type(opt["ranked"]) is not bool:
                raise ValueError("Repeated shape or unknown source")
            drawings.apply({**self.body, **menu}, LETTERS[j])
            ids.add(site)
        if sum(x["ranked"] for x in opts) != min(3, len(opts)):
            raise ValueError("Missing ranked edits")
        if len(opts) < 6:
            return None
        return game.observe({**self.body, **menu})

    def advance(self, menu, decision, results):
        obs = self.options(menu)
        if obs is None:
            if decision is not None or results != []:
                raise ValueError("No action available")
            self.steps.append(dict(menu=menu, decision=None, results=[], kept=None))
            self.closed = True
            return
        letters = decision["letters"]
        if (letters == LETTERS) != (self.policy == "batch") or len(letters) > self.remaining:
            raise ValueError("Wrong candidate budget")
        new, ch = keep(self.score, letters, results)
        attempted = {menu["options"][drawings.action(c)]["carbon_sha256"] for c in letters}
        if ch is not None:
            indices = drawings.apply({**self.body, **menu}, ch)
            stamp = menu["options"][drawings.action(ch)]["carbon_sha256"]
            self.body = dict(self.body, body_carbons=indices, carbon_sha256=stamp)
        self.seen.update(attempted)
        self.score = new
        self.steps.append(dict(menu=menu, decision=decision, results=results, kept=ch))
        self.closed = self.remaining == 0

    def summary(self):
        if not self.closed:
            raise ValueError("Unfinished trajectory")
        accepted = Counter()
        reasons = Counter()
        edits, sites = Counter(), Counter()
        for item in self.steps:
            menu = item["menu"]
            reasons.update(menu["rejections"])
            if item["decision"] is not None:
                edits.update(item["decision"]["letters"])
            if item["kept"] is not None:
                j = drawings.action(item["kept"])
                accepted.update(item["kept"])
                sites.update(menu["options"][j]["fill"])
        initial = self.steps[0]["menu"]["spring_A2"]
        attempts = sum(edits.values())
        if attempts != BUDGET - self.remaining:
            raise ValueError("Inconsistent number of attempted edits")
        return dict(
            source=self.start,
            policy=self.policy,
            parent_solves=len(self.steps),
            selections=sum(a["decision"] is not None for a in self.steps),
            offered=sum(len(a["menu"]["options"]) for a in self.steps),
            available=sum(a["menu"]["available"] for a in self.steps),
            rejections=dict(sorted(reasons.items())),
            submissions=dict(sorted(edits.items())),
            candidate_solves=attempts,
            errors=sum("error" in row for a in self.steps for row in a["results"]),
            unused=self.remaining,
            accepted=sum(accepted.values()),
            carbons_restored=sum(sites.values()),
            prompts=sum("question" in (a["decision"] or {}) for a in self.steps),
            tokens=sum((a["decision"] or {}).get("tokens", 0) for a in self.steps),
            initial_A2=initial,
            final_A2=self.score,
            change_ppm=1e6 * (self.score / initial - 1),
            carbon_sha256=self.body["carbon_sha256"],
            pair_mDa=self.body["pair_mDa"],
        )
