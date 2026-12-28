"""Recover the live motor game's observations and action indices from four training tables."""

from __future__ import annotations

import math
from dataclasses import asdict
from itertools import islice

import numpy as np

from nanollm.rival import archive, game, program
from nanollm.rival.duel import DESIGNER, TESTER

from . import motor_game as motor
from .motor_env import MotorDuel, MotorRound

TABLES = ("decisions", "offers", "replies", "measurements")


def close(x, y):
    return math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-12)


def extract(rows):
    table = np.asarray([v["probabilities"] for v in rows], dtype=np.float32)
    edits = [program.Edit.parse(v["code"]) for v in rows]
    if (
        table.shape != (4, 6, 61)
        or not np.isfinite(table).all()
        or np.any(table < 0)
        or not np.allclose(table.sum(axis=-1), 1.0, atol=1e-7, rtol=1e-6)
        or any(
            table[:, k, ~np.isin(np.arange(61), axis)].any()
            for k, axis in enumerate(program.domains())
        )
        or any(np.any(table[i, np.arange(6), move.values] <= 0) for i, move in enumerate(edits))
    ):
        raise ValueError("Inconsistent behavior probabilities")
    return table


class _RecordedRound(MotorRound):
    """Only the recorded builds are valid. Do not assign a reward to a counterfactual edit."""

    def load(self, decision, answers, readings):
        self.stress = game.Installation(**decision["installation"])
        self.builds = [
            game.Build(**k) for k in [decision["parent"], *[v["build"] for v in answers]]
        ]
        self.recorded = iter(readings)
        self.cursor = 0

    def _read(self, build, case, name):
        row = next(self.recorded, None)
        if (
            row is None
            or self.cursor >= len(self.builds)
            or build != self.builds[self.cursor]
            or row["candidate"] != self.cursor
            or row["case"] != name
            or row["driver_start"] != case["start"]
            or row["clock"] != (build.clock - case["start"]) % 16
            or row["cold"] != case["cold"]
            or not close(row["pitch_ps"], case["pitch_ps"])
            or not close(row["load_pn_nm"], case["load_pn_nm"])
            or not close(row["span_angstrom"], build.span + case["span_delta"])
            or not close(row["axial_angstrom"], build.axial + case["axial_delta"])
            or not close(row["scale"], case["scale"])
            or row["support_nn"] != 8
            or row["admissible"] != (not row["failures"])
        ):
            raise ValueError(
                "Motor measurement is attached to another action, installation or case"
            )
        if row["status"] == "unseated":
            row = {k: v for k, v in row.items() if v is not None}
        # The observation formatter fills the signed load from the installation.
        return {k: v for k, v in row.items() if k not in ("load_pn_nm", "case", "candidate", "id")}

    def _launch(self, builds, installation):
        if installation != self.stress:
            raise ValueError("Installation changed during the round")
        groups = []
        for b in builds:
            groups.append(
                [
                    self._read(b, c, label)
                    for c, label in zip(installation.trials(), archive.CASES, strict=True)
                ]
            )
            self.cursor += 1
        return groups


class _Replay(MotorDuel):
    arena = _RecordedRound

    def recover(self, decision, offers, answers, readings):
        key = decision["id"]
        arm = key.split(".", 1)[0]
        self.bench.load(decision, answers, readings)
        self.reset(
            options=dict(
                parent=self.bench.builds[0].program, round=decision["round"], lane=decision["lane"]
            )
        )
        test = self.observe(TESTER)
        probs = np.asarray([v["probability"] for v in offers])
        picks = [i for i, v in enumerate(offers) if v["selected"]]
        if (
            len(picks) != 1
            or not np.isfinite(probs).all()
            or np.any(probs < 0)
            or probs[picks[0]] <= 0
            or not math.isclose(probs.sum(), 1, rel_tol=1e-6)
            or any(
                v["offer"] != i or v["installation"] != asdict(self._offers[i])
                for i, v in enumerate(offers)
            )
        ):
            raise ValueError("Changed installation menu or tester choice")
        self.step(picks[0])
        prompt = self.infos[DESIGNER]["prompt"]
        if prompt != decision["prompt"]:
            raise ValueError("Cannot reconstruct the observation prompt")
        before = self.observe(DESIGNER)
        action = self.bench.encode([r["code"] for r in answers])
        self.step(action)
        info = self.infos[DESIGNER]
        if (
            info["choice"] != decision["choice"]
            or info["diagnosis"] != decision["diagnosis"]
            or game.Build(**decision["selected"]).program != info["retained"]
            or not close(decision["reward"], info["summary"][0]["training"])
            or self.bench.cursor != 5
            or next(self.bench.recorded, None) is not None
            or self.rewards[DESIGNER] != -self.rewards[TESTER]
        ):
            raise ValueError("Incorrect retained design or reward")
        for i, row in enumerate([decision, *answers]):
            stats = info["summary"][i]
            if (
                stats["passed"] != row["passed"]
                or not close(stats["grade"], row["grade"])
                or not close(stats["training"], row["reward"])
            ):
                raise ValueError("Incorrect physical score")
            if i and (
                row["candidate"] != i
                or row["retained"] != (i == info["choice"])
                or row["correct_diagnosis"] != (None if arm == "known" else info["correct"][i - 1])
                or not close(row["advantage"], info["advantage"][i - 1])
            ):
                raise ValueError("Changed answer, diagnosis or advantage")
        return dict(
            id=key,
            arm=arm,
            prompt=prompt,
            menu=test,
            offer=picks[0],
            tester_probabilities=probs,
            observation=before,
            action=action,
            codes=info["codes"],
            field_probabilities=extract(answers),
            # Return the actual training labels after checking them on this CPU.
            # Rounding in the exponential shaping term can differ across hosts.
            rewards=np.asarray([row["reward"] for row in answers]),
            advantage=np.asarray([row["advantage"] for row in answers]),
            physical=np.asarray([row["grade"] for row in [decision, *answers]]),
            reward=float(np.mean([row["reward"] for row in answers])),
            choice=info["choice"],
            next_observation=self.observe(DESIGNER),
            retained=info["retained"],
            terminal=True,
        )


def rounds(db):
    """Yield one training transition per four replies. Exhaustion verifies all four tables."""
    cfg = motor.settings()["search"]

    def records(name):
        for batch in db.batches(name, "train", batch_size=32):
            yield from batch.to_pylist()

    streams = {k: records(k) for k in TABLES}

    def take(k, n, key):
        items = list(islice(streams[k], n))
        if len(items) != n or any(v["id"] != key for v in items):
            raise ValueError(f"Missing or mixed {k} for {key}")
        return items

    duel = _Replay()
    try:
        for arm in motor.ARMS:
            # The first frozen and online rounds are physically identical. The tables store one copy.
            for step in range(int(arm == "frozen"), cfg["rounds"]):
                for lane in range(cfg["lanes"]):
                    key = f"{arm}.{step:03}.{lane:02}"
                    c = cfg["children"]
                    (item,) = take("decisions", 1, key)
                    if item["round"] != step or item["lane"] != lane:
                        raise ValueError("Out of order Motor League decision")
                    yield duel.recover(
                        item,
                        take("offers", cfg["offers"], key),
                        take("replies", c, key),
                        take("measurements", 4 * (1 + c), key),
                    )
        if any(next(s, None) is not None for s in streams.values()):
            raise ValueError("Unmatched motor training data")
    finally:
        duel.close()
