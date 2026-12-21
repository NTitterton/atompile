"""Two simultaneous design policies facing the same new perturbations each round."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass

from nanollm.posttrain.arena import duel

from . import questions, space
from .design import decode, validate


@dataclass(frozen=True)
class Outcome:
    codes: tuple[str, ...]
    reward: float
    utility: float
    nominal: float
    worst: float
    passed: tuple[bool, ...]
    status: tuple[str, ...]
    delivery: tuple[float | None, ...]
    reaction: tuple[float | None, ...]


@dataclass(frozen=True)
class View:
    prompt: str
    fields: tuple[tuple[str, ...], ...]
    history: tuple[Outcome, ...]
    remaining: int

    @property
    def done(self):
        return not self.remaining

    def sample(self, rng):
        if self.done:
            raise RuntimeError("No more moves in this match")
        return tuple(menu[int(rng.integers(len(menu)))] for menu in self.fields)


def observed(attempt, reward):
    trial = attempt["outcomes"]
    return Outcome(
        tuple(space.program_codes(attempt["program"])),
        float(reward),
        attempt["utility"],
        trial[0]["utility"],
        min(y["utility"] for y in trial),
        tuple(y["admissible"] for y in trial),
        tuple(y["status"] for y in trial),
        tuple(y.get("delivery_fraction") for y in trial),
        tuple(y.get("peak_reaction_nn") for y in trial),
    )


def validate_settings(*, rounds, workers, full_cycle, powered):
    if type(full_cycle) is not bool or type(powered) is not bool:
        raise ValueError("Expected boolean full_cycle and powered settings")
    if not (
        type(rounds) is int and 1 <= rounds <= 128 and type(workers) is int and 1 <= workers <= 12
    ):
        raise ValueError("Expected 1 to 128 rounds and 1 to 12 workers")


class AssemblyDuel:
    """Give each player its own View. Neither proposal is revealed before both commit.

    Each step compares the two programs over nominal and perturbed drives.
    Motor mode adds a cold reverse start. Reset reuses the in-memory rotor
    library. Pass a new seed for a different sequence.
    """

    def __init__(self, *, rounds=1, workers=2, full_cycle=False, powered=False, domain=None):
        validate_settings(rounds=rounds, workers=workers, full_cycle=full_cycle, powered=powered)
        self._domain = domain if domain is not None else space.Domain()
        self._rounds = rounds
        self._jobs = workers
        self._cycle = full_cycle
        self._powered = powered
        self._views = None

    def reset(self, request, *, seed=0):
        if not isinstance(request, dict) or type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Supply an operating window and a nonnegative 63-bit seed")
        spec = validate(request)
        recipe = dict(
            seed=seed,
            play=dict(
                stresses=2, dt=0.01 if self._cycle else 0.02, pitches="cycle" if self._cycle else 2
            ),
        )
        if self._powered:
            recipe["motor"] = dict(stiffness_n_m=100.0, damping_ratio=0.3)
            recipe["play"].update(stresses=3, pitches="cycle" if self._cycle else 4)
        choices = self._domain.choices(spec.window.pair)
        fields = tuple(tuple(f"{j}{k:02d}" for k in items) for j, items in enumerate(choices))
        ref = self._domain.measure((spec, space.CENTER, {}, 2, 0.02))
        view = View(questions.prompt(spec, ref), fields, (), self._rounds)
        self._request = spec
        self._recipe = recipe
        self._reference = ref
        self._choices = choices
        self._rows = []
        self._views = (view, view)
        return self._views

    def _measure(self, job):
        if not self._powered:
            return self._domain.measure(job)
        from nanollm.library import motor_score, powered

        req, program, case, pitches, dt = job
        mesh, mount = self._domain.build(req.window, program)
        if pitches == "cycle":
            pitches = math.lcm(mesh.driver.teeth, mesh.follower.teeth)
        settings = dict(dt=dt, pitches=pitches)
        trial = powered.measure(mesh, mount, req, case, settings, self._recipe["motor"])
        grade = motor_score.grade(trial, req)
        if grade["admissible"] != trial["admissible"] or grade["credit"] != trial["credit"]:
            raise ValueError("Motor grade and load accounting disagree")
        return dict(trial, **grade)

    def _compare(self, codes):
        # A single-request version of the training Arena, with no Torch dependency.
        cfg = self._recipe["play"]
        req = self._request
        cases = space.stresses(self._recipe, req, "play", 0, len(self._rows))
        moves = dict.fromkeys(map(tuple, codes))
        jobs = [
            (req, list(move), case, cfg["pitches"], cfg["dt"]) for move in moves for case in cases
        ]
        with ThreadPoolExecutor(self._jobs) as pool:
            measured = list(pool.map(self._measure, jobs))
        if not all(math.isfinite(t["utility"]) for t in measured):
            raise ValueError("Nonfinite drive utility")
        n = len(cases)
        outcomes = {key: measured[i * n : (i + 1) * n] for i, key in enumerate(moves)}
        attempts = []
        for move in codes:
            panel = outcomes[tuple(move)]
            attempts.append(dict(program=move, utility=space.robustness(panel), outcomes=panel))
        return dict(index=0, request=req.record(), conditions=cases, attempts=attempts)

    def step(self, left, right):
        if self._views is None or self._views[0].done:
            raise RuntimeError("Call reset before a new match")
        if left is None or right is None:
            raise ValueError("Both players must submit a complete program")
        codes = [decode(tokens, self._choices) for tokens in (left, right)]
        row = self._compare(codes)
        a, b = row["attempts"]
        scores = tuple(map(float, duel(a["utility"], b["utility"])))
        self._views = tuple(
            View(v.prompt, v.fields, (*v.history, observed(t, r)), v.remaining - 1)
            for v, t, r in zip(self._views, (a, b), scores, strict=True)
        )
        self._rows.append(dict(**row, returns=list(scores)))
        return self._views, scores, self._views[0].done

    def audit(self):
        if self._views is None or not self._views[0].done:
            raise RuntimeError("The match is still open")
        return deepcopy(
            dict(
                settings=self._recipe,
                rounds=self._rounds,
                request=self._request.record(),
                reference=self._reference,
                episodes=self._rows,
            )
        )
