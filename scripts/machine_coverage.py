"""Check every placement option, sampled assembly and published machine prompt in AtomPile v1."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile import machines, workspace
from atompile.curriculum import examples
from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot
from nanollm import drive_game
from nanollm.posttrain import moving_arena
from nanollm.revision import episode

ROOT = Path(__file__).resolve().parents[1]


def stream(data, name, part, keys=None):
    for b in data.batches(name, part, columns=keys, batch_size=512):
        yield from b.to_pylist()


def stats(game):
    """One pass requires a single program to meet every stress, including the nominal case."""
    center = game.feasible[:, game.center]
    full = game.feasible.all(axis=1)
    teacher = game.actions.index(game.teacher)
    best = int(game.robust.argmax())
    if np.any(full & ~center):
        raise ValueError("Inconsistent nominal and all-stress passes")
    return Counter(
        requests=1,
        legal_choices=len(full),
        checks=int(game.feasible.size),
        nominal_choices=int(center.sum()),
        robust_choices=int(full.sum()),
        nominal_possible=int(center.any()),
        robust_possible=int(full.any()),
        one_robust_choice=int(full.sum() == 1),
        nominal_best_passed_nominal=int(center[teacher]),
        nominal_best_passed_all=int(full[teacher]),
        robust_best_passed_all=int(full[best]),
        reference_passed_all=int(full[game.baseline]),
    )


def check_drive(ex, game, record):
    """Verify the opponent's feedback and action scores against the source measurements."""
    brief = moving_arena.MovingBrief(**json.loads(ex.details))
    feedback = episode.feedback(brief.outcomes(), brief, ex.actions)
    if (record.id, record.mesh, record.prompt) != (ex.id, ex.object, ex.prompt):
        raise ValueError("Different inputs in the portable drive environment")
    for i, (row, item) in enumerate(zip(feedback, record.table, strict=True)):
        if (
            item.line != episode.measurement(row)
            or item.nominal_pass != bool(game.feasible[i, game.center])
            or item.passed != int(game.feasible[i].sum())
        ):
            raise ValueError("Changed action measurement")
        for key, val in row.items():
            got = getattr(item, key)
            if got != val and not (
                type(val) is float
                and type(got) is float
                and math.isclose(val, got, abs_tol=1e-12, rel_tol=1e-12)
            ):
                raise ValueError(f"Different portable action field {key}")


def placements(data, prompts):
    """Restore the source tables in isolation, without scoring from any local run directories."""
    path = "environment/drive.json.gz"
    exported = drive_game.load(data.root / path, sha256=data.files[path]["sha256"])
    out = {}
    with TemporaryDirectory(prefix="machine-screens-") as tmp:
        study = Path(tmp) / "study"
        workspace.restore(data.root, study, machines.PLACEMENTS, sha256=data.sha256)
        with chdir(study):
            for split in machines.SPLITS:
                drive = {r.id: r for r in exported[split]}
                out[split] = {}
                for task in machines.PLACEMENTS:
                    detail = defaultdict(Counter)
                    q = prompts[split][task].copy()
                    for ex in examples([Path(".local/trial") / task / (split + ".parquet")]):
                        if q.pop(ex.id) != machines.encode(ex, split):
                            raise ValueError("Placement prompt or action menu differs")
                        game = moving_arena.game_for(ex)
                        if game.actions != ex.actions or game.teacher != ex.answer:
                            raise ValueError("Nominal winner differs")
                        if task == "drive":
                            check_drive(ex, game, drive.pop(ex.id))
                        detail[ex.object].update(stats(game))
                    if q or not detail:
                        raise ValueError("Missing requests")
                    total = Counter()
                    for row in detail.values():
                        total.update(row)
                    out[split][task] = dict(total=total, by_part=dict(sorted(detail.items())))
                    print(
                        split, task, total["robust_possible"], "of", total["requests"], flush=True
                    )
                if drive:
                    raise ValueError("Unmatched portable drive request")
    return out


def prompt_index(data):
    parts = {}
    seen = set()
    for split in machines.SPLITS:
        tasks = {t: {} for t in (*machines.PLACEMENTS, "assembly")}
        for r in stream(data, "machine_prompts", split):
            if (
                r["split"] != split
                or (r["target"] is None) != (split != "train")
                or r["id"] in seen
            ):
                raise ValueError("Repeated prompt or exposed answer")
            task = tasks[r["task"]]
            if r["request_id"] in task:
                raise ValueError("Duplicate request")
            seen.add(r["id"])
            task[r["request_id"]] = r
        parts[split] = tasks
    return parts


def requested(data, prompts, split, task):
    q = {}
    expected = prompts[split]["assembly"]
    new_test = split == "test" and task != "assembly"
    if new_test:
        # The 16-program experiments reserved a separate set of 128 windows.
        other = "library" if task == "powered" else "powered"
        expected = {r["request_id"]: r for r in stream(data, other + "_prompts", split)}
        if set(expected) & set(prompts[split]["assembly"]):
            raise ValueError("Unexpected reuse of the original assembly test")
    for r in stream(data, task + "_prompts", split):
        i = r["request_id"]
        if i in q or r["split"] != split:
            raise ValueError("Repeated or misplaced assembly")
        if i in expected:
            ref = expected[i]
            if ref["prompt"] != r["prompt"] or ref["legal_codes"] != r["legal_codes"]:
                raise ValueError("Inconsistent edits or mounting menu")
            if task == "assembly" and ref["target"] != r["target"]:
                raise ValueError("Assembly label changed")
        else:
            raise ValueError("Unexpected extra request")
        q[i] = r
    if not expected.keys() <= q.keys():
        raise ValueError("Missing assembly request")
    return q


def supervised(data, prompts):
    q = requested(data, prompts, "train", "assembly")
    outcomes = defaultdict(dict)
    for r in stream(data, "assembly_scores", "train"):
        k, j = r["request_id"], r["candidate"]
        a = q[k]
        if r["window_id"] != a["window_id"] or r["pair"] != a["pair"] or j in outcomes[k]:
            raise ValueError("Repeated or mismatched candidate")
        codes = tuple(r["codes"])
        if any(code not in opts for code, opts in zip(codes, a["legal_codes"], strict=True)):
            raise ValueError("Unknown edit")
        if r["chosen"] != (r["codes"] == a["target"]):
            raise ValueError("Teacher and program label differ")
        outcomes[k][j] = codes, r["admissible"], r["utility"], r["chosen"]
    result = defaultdict(Counter)
    for k, r in q.items():
        choices = outcomes[k]
        wins = [row for row in choices.values() if row[-1]]
        if (
            set(choices) != set(range(32))
            or len(wins) != 1
            or len({v[0] for v in choices.values()}) != 32
            or wins[0][2] != max(v[2] for v in choices.values())
            or wins[0][2] != r["target_utility"]
        ):
            raise ValueError("Inconsistent supervision")
        count = sum(v[1] for v in choices.values())
        result[r["pair"]].update(
            requests=1,
            tested=32,
            passed=count,
            with_pass=int(count > 0),
            one_passing=int(count == 1),
            teacher_passed=int(wins[0][1]),
        )
    return summary(result)


def summary(result):
    total = Counter()
    for v in result.values():
        total.update(v)
    return dict(total=total, by_pair=dict(sorted(result.items())))


def attempts(data, prompts, split, task):
    q = requested(data, prompts, split, task)
    modes = {"assembly": {"play": 32, "validation": 12, "test": 7}}
    n = modes[task][split] if task == "assembly" else 16
    challenges = {
        "assembly": {"play": 3, "validation": 3, "test": 4},
        "library": {"play": 3, "validation": 4, "test": 4},
        "powered": {"play": 2, "validation": 4, "test": 4},
    }[task][split]
    expected = {0, 3} if challenges == 2 else set(range(challenges))
    cols = ["request_id", "pair", "window_id", "codes", "challenge", "candidate", "admissible"]
    cols += (
        ["refined", "pitches"] if task == "powered" else ["method", "epoch", "requested_pitches"]
    )
    grouped = defaultdict(lambda: defaultdict(dict))
    for r in stream(data, task + "_motion", split, cols):
        if r.get("refined") or (task == "library" and r["method"] != "library"):
            continue
        k = r["request_id"]
        a = q[k]
        codes = tuple(r["codes"])
        j = r["candidate"]
        c = r["challenge"]
        key = (r.get("epoch"), r.get("method"), j)
        trial = grouped[k][key]
        if (
            r["pair"] != a["pair"]
            or r["window_id"] != a["window_id"]
            or c in trial
            or (task != "assembly" and (not 0 <= j < 16 or r["codes"] != a["programs"][j]))
            or any(code not in opts for code, opts in zip(codes, a["legal_codes"], strict=True))
        ):
            raise ValueError("Inconsistent program or repeated stress")
        trial[c] = codes, r["admissible"], r.get("pitches", r.get("requested_pitches"))
    result = defaultdict(Counter)
    for k, r in q.items():
        tests = grouped[k]
        if len(tests) != n:
            raise ValueError("Wrong number of proposals")
        passed = 0
        successes = 0
        unique = set()
        either = 0
        for by_condition in tests.values():
            if (
                set(by_condition) != expected
                or len({(v[0], v[2]) for v in by_condition.values()}) != 1
            ):
                raise ValueError("Different designs in one stress test")
            unique.add(by_condition[0][0])
            hits = sum(v[1] for v in by_condition.values())
            passed += int(hits == challenges)
            either += int(hits > 0)
            successes += hits
        result[r["pair"]].update(
            requests=1,
            attempts=n,
            distinct_choices_in_requests=len(unique),
            conditions=n * challenges,
            individual_passes=successes,
            all_conditions_passed=passed,
            with_pass=int(passed > 0),
            with_partial_or_full=int(either > 0),
        )
    return summary(result)


def assembly(data, prompts):
    result = {"assembly": {"train": supervised(data, prompts)}}
    for task in ("assembly", "library", "powered"):
        for part in machines.SPLITS[1:]:
            row = attempts(data, prompts, part, task)
            result.setdefault(task, {})[part] = row
            t = row["total"]
            print(task, part, t["with_pass"], "of", t["requests"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("v1", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    pins = json.loads((ROOT / "reports/snapshots.json").read_bytes())["snapshots"]
    data = {k: Snapshot(a.v1 / k, sha256=pins[k]["sha256"]) for k in ("machines", "atompile")}
    if a.out.resolve().is_relative_to(a.v1.resolve()):
        p.error("Write the audit outside the snapshots")
    small = data["machines"]
    prompts = prompt_index(small)
    programs = assembly(data["atompile"], prompts)
    grids = placements(small, prompts)
    atomic_json(
        a.out,
        dict(snapshots={k: d.sha256 for k, d in data.items()}, placements=grids, programs=programs),
    )


if __name__ == "__main__":
    main()
