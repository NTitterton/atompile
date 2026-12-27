"""Propose a cut and a mounting together from one recorded GPT-OSS observation.

This module reads frozen inputs, weights and approximate motions only. Direct
test results and the simulator's installation errors are intentionally separate.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import joint, turn_state
from . import joint_motion as jm
from . import joint_picker as jp
from . import joint_trials as trial

POLICIES = (
    "league",
    "supervised",
    "direct",
    "no_state",
    "intact",
    "estimated",
    "first_edit",
    "fixed",
    "search",
    "search_intact",
)
FORMAT = "nanollm-joint-players-v1"


@lru_cache(maxsize=1)
def _installed():
    """Decode the pinned records once per process for repeated interactive queries."""
    rows, h = jm.questions()
    h.setflags(write=False)
    return rows, h


def observation(*, index=None, state=None):
    if (index is None) == (state is None):
        raise ValueError("Use one S8-H16 request index or state file")
    if state is not None:
        z = turn_state.read(state)
        row = z.row
        if row["mesh"] != joint.PAIR:
            raise ValueError("Expected a recorded S8-H16 observation")
        return row, z.values["hidden"], dict(index=None, state_sha256=z.sha256)
    if type(index) is not int or not 1 <= index <= 320:
        raise ValueError("Use an S8-H16 index from 1 to 320")
    rows, h = _installed()
    return (
        dict(rows[index - 1]),
        h[index - 1 : index],
        dict(index=index, state_sha256=jm.turn_head.PIN),
    )


def assembly(brief, program, code):
    mount = trial.location(brief, code)
    mesh = trial.geometry(program)
    cuts = jm.catalog()[program]
    shapes = joint.parts_bank()
    rotors = {}
    for j, name in enumerate(("driver", "follower")):
        body = shapes[j][cuts[j]]
        rotors[name] = dict(
            part=joint.KEYS[j],
            cut=cuts[j],
            rows=list(body.recipe),
            sites=len(body.part.atoms),
            caps=len(body.caps),
            deleted=len(body.removed),
        )
    return dict(
        program=program,
        code=code,
        **rotors,
        atoms=len(mesh.driver.atoms) + len(mesh.follower.atoms),
        span_angstrom=mount.span,
        axial_angstrom=mount.axial,
        clock=mount.clock,
    )


def forecast(bank, brief, item, program, code):
    """Read the estimated operating conditions for one physical location."""
    action = jm.ta.CODES.index(code)
    at = np.full((1, joint.N), action, int)
    records = bank.lookup([item], at)[0, program]
    passed = jm.fe.passed(records, brief.support)
    score = records[:, -1] * passed
    return dict(
        estimated_score=float(trial.utility(score)),
        estimated_delivery=float(score.mean()),
        estimated_passes=int(passed.sum()),
        cases={
            k: dict(
                status=jm.fe.ft.STATES[int(v[0])],
                passed=bool(passed[i]),
                credit=float(score[i]),
                reaction_nn=float(v[5]) if v[0] else None,
                r_over_sigma=float(v[6]) if v[0] else None,
            )
            for i, (k, v) in enumerate(zip(jm.ta.CASES, records, strict=True))
        },
    )


def player_files(name, weights):
    if name not in joint.LIBRARIES:
        raise ValueError("Use one of the two edit menus")
    return Path(weights) / f"joint-{name}.safetensors"


@dataclass(frozen=True)
class Agent:
    bank: jm.Bank
    model: jp.Players
    fixed: int
    model_sha: str
    table_sha: str

    @property
    def library(self):
        return self.model.library

    @classmethod
    def open(cls, *, library="suggested", weights=None, table=None):
        """Externally supplied files must have the exact registered contents."""
        from .joint_assets import TABLE, locate
        from .joint_release import ESTIMATES, PLAYERS

        if library not in joint.LIBRARIES:
            raise ValueError("Use suggested or matched edits")
        study, _ = trial.protocol()
        cert = PLAYERS[library]
        if (
            cert["fixed"] not in joint.LIBRARIES[library]
            or study["menu"]["selector"] != "motion.direct"
            or tuple(study["training"]["seeds"]) != jp.SEEDS
        ):
            raise ValueError("Different menu or model training recipe")
        file = (
            player_files(library, weights)
            if weights is not None
            else locate(jm.ROOT, f"weights/joint-{library}.safetensors")
        )
        model = jp.Players.open(file, library=library, sha256=cert["sha256"])
        bank = jm.Bank.open(
            table if table is not None else locate(jm.ROOT, TABLE), sha256=ESTIMATES
        )
        return cls(bank, model, cert["fixed"], cert["sha256"], ESTIMATES)

    def decisions(self, *, index=None, state=None, seed=None):
        row, h, source = observation(index=index, state=state)
        b = trial.brief(row)
        prompt = row["prompt"]
        loc, search, _ = jm.propose(self.bank, [prompt], h)
        x = jp.observe(self.bank, [prompt], h, loc)
        choices = joint.LIBRARIES[self.library]
        probabilities = {
            role: self.model.predict(x, policy=role, seed=seed)[0] for role in jp.RULES
        }
        picks = {
            role: choices[int(probabilities[role].round(10).argmax())]
            for role in ("league", "supervised", "direct", "no_state")
        }
        picked = jp.physical(x.arrays(self.library)[2])
        picks.update(
            intact=0, estimated=choices[int(picked[0])], first_edit=choices[1], fixed=self.fixed
        )
        chosen = {k: (m, int(loc[0, m])) for k, m in picks.items()}
        for role, k in (
            ("search", 1 + list(joint.LIBRARIES).index(self.library)),
            ("search_intact", 0),
        ):
            chosen[role] = tuple(map(int, search[0, k]))
        if tuple(chosen) != POLICIES:
            raise ValueError("Unexpected designer list")
        item = jm.coordinate_inputs.parse(prompt)

        def describe(m, a):
            code = jm.ta.CODES[a]
            return dict(
                **assembly(b, m, code),
                **forecast(self.bank, b, item, m, code),
            )

        moves = []
        for j, m in enumerate(choices):
            physical = describe(m, int(loc[0, m]))
            physical["probabilities"] = {
                k: float(v[j]) for k, v in probabilities.items() if k in picks
            }
            moves.append(physical)
        return dict(
            format=FORMAT,
            **source,
            id=row["id"],
            mesh=row["mesh"],
            prompt=prompt,
            details=row["details"],
            model=jm.turn_head.REVISION,
            library=self.library,
            forecast_sha256=self.table_sha,
            policy_sha256=self.model_sha,
            seed=seed,
            menu=moves,
            selected={
                name: dict(program=m, code=jm.ta.CODES[a]) for name, (m, a) in chosen.items()
            },
            searches={role: describe(*chosen[role]) for role in ("search", "search_intact")},
            stress={
                role: {k: float(v) for k, v in zip(jm.ta.CASES, probabilities[role], strict=True)}
                for role in ("tester", "tester_no_state")
            },
        )


def selection(book, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown decision policy")
    if policy in book["searches"]:
        result = book["searches"][policy]
    else:
        result = next(
            r for r in book["menu"] if r["program"] == book["selected"][policy]["program"]
        )
    if any(result[k] != v for k, v in book["selected"][policy].items()):
        raise ValueError("Inconsistent assembly")
    return result
