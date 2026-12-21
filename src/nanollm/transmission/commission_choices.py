"""Translate a measured warm reading into one choice without exposing simulator state."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import commission as study

MODEL = Path("artifacts/models/nanollm-commission")
COHORTS = ("parent", "supervised", "self_play", "recommended")
READINGS = (
    ("throughput", "mean speed / target"),
    ("late_throughput", "second-half speed / target"),
    ("work_vs_ideal", "work / ideal"),
    ("delivery_fraction", "delivered fraction"),
    ("min_r_over_sigma", "least r / sigma"),
    ("peak_phase_teeth", "peak error (teeth)"),
    ("peak_reaction_nn", "peak reaction (nN)"),
    ("min_travel_angstrom", "minimum travel (A)"),
    ("max_travel_angstrom", "maximum travel (A)"),
)


def prompt(case, reading):
    """Only observable quantities. Never inject an installation index or the hidden contact law."""
    numbers = ", ".join(
        f"{label} {reading[k]:.4f}" for k, label in READINGS if reading.get(k) is not None
    )
    state = reading["status"]
    if reading["failures"]:
        state += " (" + ", ".join(reading["failures"]) + ")"
    return (
        "Adjust a 16-tooth driver and 32-tooth follower. Reference output load "
        f"{case['load']:+d} pN nm. Constant input torque is half that. Target 150 ps per tooth. "
        "Output spring 100 N/m. Limit reaction to 8 nN. "
        f"Measured spacing {case['span']:.6f} A and axial offset {case['axial']:.6f} A.\n"
        f"With both teeth relieved, an eight-pitch warm trial at these settings was {state}. "
        + (numbers + ". " if numbers else "")
        + "Maximize useful work and efficiency over a longer warm trial. "
        "Aim for mean speed within 20% and second-half speed within 10% of target.\n"
        "Choose one three-digit code. Digit 1 adds -0.4, 0 or +0.4 A to spacing (0, 1, 2). "
        "Digit 2 adds -1.5, 0 or +1.5 A to axial offset (0, 1, 2). "
        "Digit 3 selects stock (0) or relieved (1) follower. Driver stays relieved. "
        "Keep 111 for no change. Reply with the code only."
    )


@dataclass
class Data:
    prompts: dict
    rewards: dict
    proofs: dict
    fixed: str

    def receipt(self):
        return dict(
            prompts={r: study.fingerprint(self.prompts[r]) for r in self.prompts},
            rewards={r: study.fingerprint(x.tolist()) for r, x in self.rewards.items()},
            trials=study.fingerprint(self.proofs),
            fixed=self.fixed,
        )


def inputs(root, spec, stamp):
    """There is no loop over test alternatives, even after subsequent testing."""
    prompts = {r: [] for r in study.ROLES}
    rewards = {r: np.empty((len(spec["windows"][r]), len(study.CODES))) for r in study.ROLES[:-1]}
    proofs = {}
    for key in study.schedule(spec, False):
        role, i, mode, code = key
        d = study.result(root, key, spec, stamp)
        proofs["/".join(map(str, key))] = study.fingerprint(d)
        if mode == "read":
            prompts[role].append(prompt(spec["windows"][role][i], d))
        else:
            rewards[role][i, study.CODES.index(code)] = study.utility(d)
    fixed = study.CODES[int(rewards["supervision"].mean(0).argmax())]
    if len({t for group in prompts.values() for t in group}) != 320 or any(
        not np.isfinite(x).all() or np.any((x < 0) | (x > 1)) for x in rewards.values()
    ):
        raise ValueError("Duplicate prompt or invalid utility")
    return Data(prompts, rewards, proofs, fixed)


def rank_epochs(history, validation):
    """Choose only on the short validation trials. List the best updated league separately."""
    order = ["parent", *[f"sft-{i}" for i in range(1, 7)], *[f"rl-{i}" for i in range(1, 9)]]
    if [h["name"] for h in history] != order or len(validation) != 32:
        raise ValueError("Unexpected training sequence")
    for h in history:
        choices = [study.CODES.index(c) for c in h["predictions"]]
        if len(choices) != len(validation) or h["utility"] != float(
            validation[np.arange(len(choices)), choices].mean()
        ):
            raise ValueError("Validation metric changed")

    def top(rows):
        return max(rows, key=lambda h: h["utility"])["name"]

    return dict(
        parent=order[0],
        supervised=top(history[:7]),
        self_play=top(history[7:]),
        recommended=top(history),
    )


def check_predictions(seal, data, fit):
    chosen = rank_epochs(fit["history"], data.rewards["validation"])
    if (
        seal["choice"] != chosen
        or fit["choice"] != chosen
        or set(seal["predictions"]) != set(COHORTS)
        or seal["inputs"] != data.receipt()
        or fit["inputs"] != data.receipt()
    ):
        raise ValueError("Choice differs from validation or recorded inputs")
    seen = {}
    for name in COHORTS:
        group = seal["predictions"][name]
        if len(group) != len(data.prompts["test"]) or any(c not in study.CODES for c in group):
            raise ValueError("Invalid prediction list")
        if seen.setdefault(chosen[name], group) != group:
            raise ValueError("Two choices for one snapshot")
    return chosen


def locked(root, spec, stamp, *, model=MODEL):
    """Require all weights, validation data, decisions and fitting outcomes before test."""
    path = root / "sealed.json"
    seal = study.read(path)
    fit = study.read(root / "fit.json")
    info = study.read(model / "designer.json")
    if (
        seal["recipe"] != stamp
        or fit["recipe"] != stamp
        or seal["fit"] != digest(root / "fit.json")
        or seal["designer"] != digest(model / "designer.json")
        or info["choice"]["format"] != "commission-v1"
        or info["choice"]["recommended"] != seal["choice"]["recommended"]
        or set(info["files"]) != {"adapter_config.json", "adapter_model.safetensors"}
        or any(digest(model / k) != v for k, v in info["files"].items())
        or fit["duels"] != digest(root / "duels.json")
    ):
        raise ValueError("Weights or training receipt changed")
    data = inputs(root, spec, stamp)
    chosen = check_predictions(seal, data, fit)
    files = {h["name"]: h["checkpoint"] for h in fit["history"]}
    for name in set(chosen.values()):
        if digest(root / "weights" / (name + ".safetensors")) != files[name]:
            raise ValueError("Damaged epoch weights")
    return digest(path)
