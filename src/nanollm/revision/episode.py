"""Separate the simulator, the policy's observation and its learning target."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np

from atompile.tasks import Example
from nanollm.gears import kinetic
from nanollm.posttrain.arena import GEAR_ACTIONS
from nanollm.posttrain.moving_arena import CENTER, MovingBrief, recorded

INTRO = (
    "Improve the installation in at most five trials. The highest robust utility wins. "
    "Each trial includes all 36 stresses. Columns are code, robust, nominal, passed, "
    "spacing effect, axial effect, worst status, peak nN and minimum r/σ. "
    "Effects are mean utility at positive error minus mean at negative error. "
    "Utilities and effects are in thousandths."
)
END = "Return a single unused XYZ code."
OFFSETS = kinetic.OFFSETS
TASK = "drive_revision"


def bound(values, fn):
    data = values[np.isfinite(values)]
    return None if not len(data) else float(fn(data))


def feedback(data, brief, actions):
    """Summarize only proposals already paid for, preserving their observation order."""
    scores, ok, _ = kinetic.assess(data, brief.support, brief.goal)
    if scores.shape != (len(actions), 36) or not np.isfinite(scores).all():
        raise ValueError("Expected the original short stress grid")
    result = []
    for i, code in enumerate(actions):
        u = scores[i]
        worst = int(np.argmin(u))
        effect = [float(u[row > 0].mean() - u[row < 0].mean()) for row in OFFSETS[:2]]
        result.append(
            dict(
                code=code,
                robust=float(0.25 * u[CENTER] + 0.25 * u.mean() + 0.5 * u.min()),
                nominal=float(u[CENTER]),
                passed=int(ok[i].sum()),
                spacing=effect[0],
                axial=effect[1],
                failure=kinetic.STATES[int(data["state"][i, worst])],
                peak_nn=bound(data["peak_reaction_nn"][i], np.max),
                min_ratio=bound(data["min_r_over_sigma"][i], np.min),
            )
        )
    return result


def measurement(item):
    def show(k):
        x = item[k]
        return "?" if x is None else f"{x:.2f}"

    return " ".join(
        [
            item["code"],
            str(round(item["robust"] * 1000)),
            str(round(item["nominal"] * 1000)),
            str(item["passed"]),
            str(round(item["spacing"] * 1000)),
            str(round(item["axial"] * 1000)),
            item["failure"],
            show("peak_nn"),
            show("min_ratio"),
        ]
    )


def prompt(base, seen, observed):
    if type(observed) is not bool or not 1 <= len(seen) <= 4:
        raise ValueError("Expected one to four measured proposals")
    history = (
        "\n".join(measurement(v) for v in seen)
        if observed
        else ("Scores hidden. Already tried " + " ".join(v["code"] for v in seen))
    )
    return "\n".join([base, INTRO, history, END])


@dataclass(frozen=True)
class State:
    parent: Example
    codes: tuple[str, ...]
    visible: bool

    def __post_init__(self):
        if (
            self.parent.task != "drive"
            or self.parent.actions != GEAR_ACTIONS
            or type(self.visible) is not bool
            or not 1 <= len(self.codes) <= 4
            or len(set(self.codes)) != len(self.codes)
            or not set(self.codes) <= set(self.parent.actions)
        ):
            raise ValueError("Invalid history for a five-call drive episode")

    @property
    def brief(self):
        return MovingBrief(**json.loads(self.parent.details))

    @property
    def legal(self):
        return tuple(c for c in self.parent.actions if c not in self.codes)

    def observe(self):
        b = self.brief
        points = [b.point(code) for code in self.codes]
        data = recorded(b.mesh).stress(points, b.load, b.pitch)
        return feedback(data, b, self.codes)

    def text(self):
        seen = self.observe() if self.visible else [dict(code=c) for c in self.codes]
        return prompt(self.parent.prompt, seen, self.visible)

    def game(self, original=None):
        """Reward players on their best design including the shared incumbent."""
        game = original or self.brief.payoffs()
        if game.actions != self.parent.actions:
            raise ValueError("Different available actions")
        values = dict(zip(game.actions, game.robust.tolist(), strict=True))
        incumbent = max(values[c] for c in self.codes)
        raw = np.array([values[c] for c in self.legal])
        return SimpleNamespace(
            actions=self.legal, utility=raw, incumbent=incumbent, robust=np.maximum(raw, incumbent)
        )

    def example(self, original=None):
        game = self.game(original)
        details = dict(
            parent=self.parent.id,
            brief=asdict(self.brief),
            codes=list(self.codes),
            visible=self.visible,
        )
        return Example(
            self.parent.split,
            self.parent.group,
            TASK,
            "moore",
            self.parent.object,
            (),
            self.text(),
            self.legal,
            self.legal[int(game.utility.argmax())],
            json.dumps(details, sort_keys=True, allow_nan=False, separators=(",", ":")),
        )

    @classmethod
    def read(cls, row, parents):
        meta = json.loads(row.details)
        parent = parents[meta["parent"]]
        state = cls(parent, tuple(meta["codes"]), meta["visible"])
        if row != state.example():
            raise ValueError("Revision prompt, answer or original request changed")
        return state


def trace(ex, actions):
    """Return an auditable evaluation, even when no proposal improves the installation."""
    if (
        ex.task != "drive"
        or len(set(actions)) != len(actions)
        or not actions
        or not set(actions) <= set(ex.actions)
    ):
        raise ValueError("Missing or repeated proposal")
    b = MovingBrief(**json.loads(ex.details))
    data = recorded(b.mesh).stress([b.point(a) for a in actions], b.load, b.pitch)
    attempts = feedback(data, b, actions)
    best = max(attempts, key=lambda x: x["robust"])
    return dict(
        id=ex.id,
        attempts=attempts,
        best=best["code"],
        utility=best["robust"],
        passing=best["passed"] == 36,
        nominal_pass=bool(
            kinetic.assess(data, b.support, b.goal)[1][actions.index(best["code"]), CENTER]
        ),
    )


def history_score(outcomes, record):
    scores = dict(zip(outcomes.actions, outcomes.robust.tolist(), strict=True))
    if any(
        not math.isclose(m["robust"], scores[m["code"]], abs_tol=1e-10)
        or m["passed"] != int(outcomes.feasible[outcomes.actions.index(m["code"])].sum())
        for m in record["attempts"]
    ):
        raise ValueError("Observation differs from the original stress table")
