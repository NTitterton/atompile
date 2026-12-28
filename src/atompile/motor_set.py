"""Turn Motor League training starts into measured repairs and preference pairs."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import comparison, guide
from . import repair_set as labels
from .drive_choices import RIVALS, condition
from .fetch import digest
from .snapshot import Snapshot

NAME = "motor-league"
ARMS = ("motor", "frozen", "known")
ROUNDS, LANES, CHILDREN = 24, 12, 4
GEOMETRY = ("driver", "follower", "span", "axial", "clock")
STOPS = {"unseated": 1, "slipped": 2, "collision": 3}
FAULTS = {
    "energy": 4,
    "clearance": 5,
    "support": 6,
    "ratio": 7,
    "throughput": 7,
    "settled": 7,
    "phase": 8,
}
# All 44 usable cut IDs are printed in each immutable training prompt.
MENU = "Valid cuts for either rotor "


def schedule():
    for arm in ARMS:
        # Motor and Frozen had exactly the same first round, archived once.
        for step in range(int(arm == "frozen"), ROUNDS):
            for lane in range(LANES):
                yield arm, step, lane


def decisions(db):
    """Follow the archive's physical order. Never open a deployment split."""

    def stream(table, columns=None):
        for b in db.batches(table, "train", columns=columns, batch_size=64):
            yield from b.to_pylist()

    parents = stream("decisions")
    answers = stream(
        "replies",
        ["id", "candidate", "code", "build", "passed", "grade", "retained", "correct_diagnosis"],
    )
    outcomes = stream("measurements")

    def read(rows, key, candidate=None, case=None):
        r = next(rows, None)
        if r is None or r["id"] != key or r.get("candidate") != candidate or r.get("case") != case:
            raise ValueError(f"Missing or out of order Motor League row for {key}")
        return r

    for arm, step, lane in schedule():
        key = f"{arm}.{step:03}.{lane:02}"
        d = read(parents, key)
        if (d["round"], d["lane"]) != (step, lane):
            raise ValueError("Wrong round or lineage")
        moves = [read(answers, key, j) for j in range(1, CHILDREN + 1)]
        starts = [
            {case: read(outcomes, key, j, case) for case in comparison.CASES}
            for j in range(CHILDREN + 1)
        ]
        yield arm, d, moves, starts
    if any(next(seq, None) is not None for seq in (parents, answers, outcomes)):
        raise ValueError("Extra training records")


def layout(prompt, design):
    lines = [s[len(MENU) :] for s in prompt.splitlines() if s.startswith(MENU)]
    if len(lines) != 1 or not re.fullmatch(r"[0-9]{3}( [0-9]{3}){43}", lines[0]):
        raise ValueError("Missing cut definitions")
    cuts = list(map(int, lines[0].split()))
    if cuts != sorted(set(cuts)) or cuts[0] != 0 or cuts[-1] != 60:
        raise ValueError("Invalid cut menu")
    sizes = [len(design[k + "_steps"]) for k in ("span", "axial")]
    return {"axes": [range(9), cuts, cuts, *map(range, sizes), range(design["clock"])]}


def diagnosis(rows):
    """Use the modal nonzero first fault, breaking ties toward the lowest code."""
    counts = Counter()
    for row in rows.values():
        status = row["status"]
        if status in STOPS:
            counts[STOPS[status]] += 1
        elif status != "completed" or not set(row["failures"]) <= FAULTS.keys():
            raise ValueError("Unknown launch outcome")
        elif row["failures"]:
            counts[min(FAULTS[f] for f in row["failures"])] += 1
    return min(counts, key=lambda k: (-counts[k], k), default=0)


def check(row, build, trials, setup):
    """Match shaft positions, start, load and time controls before comparing work."""
    tooth, span, axial, pitch, load, scale = setup
    steps = 2 * math.ceil(8 * pitch / 0.02)
    for j, case in enumerate(comparison.CASES):
        trial = trials[case]
        signed_load = -load if j % 2 else load
        expected = {
            "span_angstrom": build["span"] + span,
            "axial_angstrom": build["axial"] + axial,
            "load_pn_nm": signed_load,
            "torque_pn_nm": signed_load / 2,
            "pitch_ps": pitch,
            "scale": scale,
            "support_nn": 8,
            "dt_ps": 16 * pitch / steps,
        }
        if (
            trial["driver_start"] != tooth
            or trial["clock"] != (build["clock"] - tooth) % 16
            or trial["cold"] != (j >= 2)
            or trial["pitches"] != 16
            or trial["requested_steps"] != steps
            or trial["admissible"] != (trial["status"] == "completed" and not trial["failures"])
            or any(
                not math.isclose(trial[k], v, rel_tol=1e-11, abs_tol=1e-12)
                for k, v in expected.items()
            )
        ):
            raise ValueError("Wrong installation, start or motor measurement")
    values = comparison.recover(row, trials, torque=True)
    return [ok for ok, *_ in values]


def observations(arm, d, moves, trials, cfg, grammar):
    """Retain every original answer alongside the command with the measured diagnosis."""
    parent = d["parent"]
    setup = condition(d["installation"], cfg)
    fault = diagnosis(trials[0])
    chosen = d["choice"]
    if (
        len(moves) != CHILDREN
        or len(trials) != CHILDREN + 1
        or d["diagnosis"] != fault
        or chosen not in range(CHILDREN + 1)
        or d["selected"] != (parent if not chosen else moves[chosen - 1]["build"])
    ):
        raise ValueError("Inconsistent selection or parent diagnosis")
    hold = f"{fault:03}{parent['driver']:03}{parent['follower']:03}000000000"
    for i, (reply, starts) in enumerate(zip([d, *moves], trials, strict=True)):
        raw = reply["code"] if i else hold
        if not re.fullmatch("[0-9]{18}", raw) or int(raw[:3]) not in grammar["axes"][0]:
            raise ValueError("Invalid proposed command")
        code = hold[:3] + raw[3:]
        b = labels.command(d, code, grammar, cfg["design"])
        if b != (reply["build"] if i else parent):
            raise ValueError("Command does not reproduce the measured machine")
        if i:
            correct = None if arm == "known" else code == raw
            if (
                reply["correct_diagnosis"] is not correct
                or (arm == "known" and code != raw)
                or reply["retained"] != (i == chosen)
            ):
                raise ValueError("Changed reply or diagnostic annotation")
        yield dict(
            id=d["id"],
            candidate=i,
            code=raw if i else None,
            command=code,
            machine=[b[k] for k in GEOMETRY],
            passed=check(reply, b, starts, setup),
            grade=labels.grade(reply["grade"]),
            retained=i == chosen,
        )


def rank(prompt, group):
    """One candidate per resulting geometry, one score per decision and geometry."""
    hold = group["observations"][0]["command"]
    machines = defaultdict(list)
    for r in group["observations"]:
        machines[tuple(r["machine"])].append(r)
    scores, ranges = {}, {}
    for items in machines.values():
        # Clipping at the mounting limits can make different commands equivalent.
        code = min((r["command"] for r in items), key=lambda s: (s != hold, s))
        grades = {}
        for r in items:
            if grades.setdefault(r["id"], r["grade"]) != r["grade"]:
                raise ValueError("Conflicting outcomes for a repeated build in one decision")
            r["representative"] = code
        scores[code] = math.fsum(grades.values()) / len(grades)
        ranges[code] = [min(grades.values()), max(grades.values())]
    decision = labels.ranked(prompt, group["decisions"], hold, scores)
    return {**group, **decision, "score_ranges": ranges}


def examples(db, cfg):
    groups = {}
    grammar = None
    for arm, d, moves, trials in decisions(db):
        prompt = d["prompt"]
        axes = layout(prompt, cfg["design"])
        if grammar is not None and axes != grammar:
            raise ValueError("The allowed edits changed between prompts")
        grammar = axes
        context = {k: d[k] for k in ("parent", "installation", "diagnosis")}
        group = groups.setdefault(prompt, dict(**context, decisions=[], observations=[]))
        if any(group[k] != v for k, v in context.items()):
            raise ValueError("Identical prompt text for different physical requests")
        group["decisions"].append(d["id"])
        group["observations"].extend(observations(arm, d, moves, trials, cfg, grammar))
    for prompt, group in groups.items():
        yield prompt, rank(prompt, group)


def build(source, dest, *, minimum=0.0):
    ref = guide.read()["editions"][NAME]
    db = Snapshot(source, sha256=ref["manifest"])
    dest = Path(dest)
    labels.check_destination(dest, minimum, db)
    path = labels.provenance(db, "rivals.json")
    if digest(path) != RIVALS:
        raise ValueError("Different geometry or installation settings")
    return labels.publish(
        db,
        dest,
        examples(db, json.loads(path.read_bytes())),
        minimum,
        include_layout=False,
        parent=db.sha256,
        version="atompile-motor-repairs-v1",
        source="https://huggingface.co/datasets/nicktitterton/atompile/tree/" + ref["revision"],
        score="Half the mean plus half the minimum capped fraction of ideal brake work, zero on failures. Four starts at up to 20 fs. No proximity bonus.",
        diagnosis="Use the modal nonzero first fault of the parent, breaking ties toward the lowest code. Use 000 if all starts pass. Code 007 covers ratio and speed. The observations retain the original proposals. Known copies the diagnosis.",
        geometry=list(GEOMETRY),
        starts=list(comparison.CASES),
        repeats="Rank builds by mean score, counting each decision once per build. The minimum for the top build must beat the maximum for the parent (supervised) or the bottom build (preferences) by more than the requested margin.",
    )
