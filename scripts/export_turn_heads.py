"""Pack only the trainable matrices and compare against the sealed choices without grading."""

from __future__ import annotations

import argparse
from pathlib import Path

import cycle_trials as records
import numpy as np
import turn_store as store
from safetensors.numpy import load, save

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears import turn_exam as exam
from nanollm.gears import turn_head as replay
from nanollm.gears.tournament import fingerprint

REPORTS = Path("reports")
panel = store.menu.panel
SOURCES = {"short": "full-fits-short.json", "scans": "scan-fit.json", "cycles": "full-fits.json"}


def decisions(group, rows):
    if group == "cycles":
        path = REPORTS / "full-choices.json"
        f = panel.read(path)
        if f["fits"] != digest(REPORTS / SOURCES[group]):
            raise ValueError("Different reference fits")
        items = f["requests"]
        ids = [r["id"] for r in items]
        table = [r["choices"] for r in items]
    else:
        src = "variation-short" if group == "short" else "scan"
        path = REPORTS / (src + "-choices.csv.gz")
        pin = panel.read(
            REPORTS / ("variation-short.json" if group == "short" else "scan-fit.json")
        )
        table = [r for r in records.rows(records.read(path, pin["csv"])) if r["role"] == "test"]
        ids = [r["id"] for r in table]
    if [q["id"] for q in rows] != ids:
        raise ValueError("Changed evaluation prompts")
    out = {}
    for name in replay.GROUPS[group]:
        key = name.replace("short.", "raw.delivery.") if group == "short" else name
        for token in ("", *(f".{k}" for k in replay.SEEDS)):
            out[name + token] = [q[key + token] for q in table]
    return digest(path), out


def recover(group, arm, seed, doc):
    if group == "scans":
        method, stage = arm.split(".")
        role = {"sft": "train", "league": "play"}[stage]
        r = doc["runs"][method]["fits"][str(seed)][role]
        f = Path("runs/scan-fits") / method / f"{role}-{seed}.safetensors"
        scale = doc["scale"]
    else:
        name = f"{arm}.{seed}"
        r = doc["fits"][name]
        if r["context"] != doc["context"] or r["arm"] != arm or r["seed"] != seed:
            raise ValueError("Changed checkpoint identity")
        f = Path("runs/full-policy") / doc["context"] / (name + ".safetensors")
        scale = r["scale"]
    data, _ = replay.checked(f, 1_000_000, r["sha256"])
    weights = load(data)
    if set(weights) != {"A", "B"}:
        raise ValueError("Not an output-only fit")
    return weights, scale


def build(group):
    cfg = store.settings()
    doc = panel.read(REPORTS / SOURCES[group])
    pin = digest(REPORTS / "full-states.json")
    if (doc["prompts"] if group == "scans" else doc["plan"]["states"]) != pin or tuple(
        cfg["seeds"]
    ) != replay.SEEDS:
        raise ValueError("Different model inputs")
    packed = {}
    for arm in replay.GROUPS[group]:
        found = [recover(group, arm, seed, doc) for seed in replay.SEEDS]
        for k in ("A", "B"):
            packed[arm + "." + k] = np.stack([d[k] for d, _ in found])
        for _, scale in found:
            if "scale" in packed and scale != packed["scale"][0]:
                raise ValueError("Changed scale")
            packed["scale"] = np.array([scale], np.float64)
    return save(packed)


def compare(group, data):
    players = replay.unpack(data, group)
    rows = exam.questions()
    states = replay.states_for(rows)
    decision, expected = decisions(group, rows)
    actual = {}
    for name, models in players.items():
        methods = {f"{name}.{k}": [v] for k, v in models.items()}
        methods[name] = list(models.values())
        for key, nets in methods.items():
            p, mass = replay.probabilities(states, nets)
            answers = [ta.CODES[k] for k in p.round(10).argmax(-1)]
            n = sum(i != j for i, j in zip(answers, expected[key], strict=True))
            if n:
                raise ValueError(f"Changed {n} choices in {key}")
            # Keep the probability summaries portable across BLAS libraries and
            # report all changes relative to the independent float64 calculation.
            diagnostic = {}
            if group == "cycles":
                p, mass = replay.probabilities(states, nets, double=True)
                alt = p.round(10).argmax(-1)
                changes = []
                for i, (winner, other) in enumerate(zip(answers, alt, strict=True)):
                    if winner != ta.CODES[other]:
                        gap = float(p[i, other] - p[i, ta.CODES.index(winner)])
                        if abs(gap) > 1e-5:
                            raise ValueError("Large projection disagreement")
                        changes.append(
                            dict(
                                id=rows[i]["id"],
                                selected=winner,
                                double=ta.CODES[other],
                                probability_gap=round(gap, 12),
                            )
                        )
                diagnostic = dict(double_changes=changes)
            actual[key] = dict(
                **diagnostic,
                choices=fingerprint(answers),
                distinct=len(set(answers)),
                min_mass=round(float(mass.min()), 10),
                mean_mass=round(float(mass.mean()), 10),
                mean_top=round(float(p.max(-1).mean()), 10),
            )
    return dict(choices=decision, models=actual, comparisons=len(rows) * len(actual))


def audit(group):
    report = REPORTS / "full-states.json"
    state = panel.read(report)["roles"]["test"]
    if (
        digest(replay.STATES) != state["states"]["sha256"]
        or state["tokens"] != replay.tokens().tolist()
        or state["prompts"]["sha256"] != exam.QUESTIONS
    ):
        raise ValueError("Different token, prompt or feature binding")
    return dict(
        features=digest(report),
        requests=exam.QUESTIONS,
        states=replay.PIN,
        tokens=replay.MAPPING,
        group=group,
        training=digest(REPORTS / SOURCES[group]),
        script=digest(Path(__file__)),
    )


def process(group, check):
    refs = audit(group)
    path = replay.source(group)
    doc = REPORTS / f"heads-{group}.json"
    if check:
        raw, sha = replay.checked(path, 10000000, replay.WEIGHTS[group])
    else:
        raw = build(group)
        replay.unpack(raw, group)
        if not path.exists():
            with path.open("xb") as out:
                out.write(raw)
        if path.read_bytes() != raw:
            raise ValueError("Existing parameters differ")
        sha = digest(path)
    result = dict(**refs, **compare(group, raw), bytes=len(raw), sha256=sha)
    if not check:
        panel.source.write_once(doc, result)
    if panel.read(doc) != result:
        raise ValueError("Different control table")
    print(group, result["comparisons"], sha, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", choices=replay.GROUPS)
    p.add_argument(
        "--verify", action="store_true", help="Only use the released matrices and decisions"
    )
    args = p.parse_args()
    for key in args.groups:
        process(key, args.verify)
