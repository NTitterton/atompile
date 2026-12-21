"""Regrade frozen choices on the portable exams. This never generates new predictions."""

import argparse
import json
import math
import tempfile
from pathlib import Path

from atompile import exam, exposure, grade, preferences, sft
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot

PLACEMENT = Path("runs/continuation/gpt-oss/test")
FORCE = Path("runs/direction/test")
REPORTS = Path("reports")


def read(path, expected=None):
    if expected is not None and digest(path) != expected:
        raise ValueError(f"Changed reference {path}")
    return json.loads(path.read_bytes())


def close(a, b):
    if not math.isclose(a, b, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"Different measured score {a}, {b}")


def controls(data, label):
    records = {}
    for family in sft.PROGRAMS:
        policy = (
            label if label != "selected" else ("recommended" if family == "library" else "powered")
        )
        answers = {}
        for r in exam._rows(data, family + "_scores", "test"):
            if policy in r["chosen_by"]:
                if not r["in_library"] or r["request_id"] in answers:
                    raise ValueError("Invalid program choice")
                answers[r["request_id"]] = " ".join(r["codes"])
        if len(answers) != 128:
            raise ValueError("Incomplete control")
        records[family] = answers
    return records


def answers(data, label, parent, local, folder, path):
    main = "self_play" if label == "selected" else label
    force = "supervised" if label == "selected" else label
    first = read(PLACEMENT / (main + ".json"), parent["results"][main]["predictions_sha256"])
    second = read(
        FORCE / "local" / (force + ".json"), local["results"]["local"][force]["predictions"]
    )
    by_id = {r["id"]: r["moves"][0] for r in first}
    by_id.update({r["id"]: r["choice"] for r in second})
    if len(by_id) != 6982:
        raise ValueError("Missing original predictions")
    panels = controls(data, label)
    with (
        (folder / "prompts.jsonl").open() as source,
        (folder / "key.jsonl").open() as keys,
        path.open("x") as f,
    ):
        for line, raw in zip(source, keys, strict=True):
            q, k = json.loads(line), json.loads(raw)
            if q["section"] in panels:
                action = panels[q["section"]].pop(k["request_id"])
            else:
                action = by_id.pop(q["id"])
            exam._dump(f, dict(id=q["id"], answer=action))
    if by_id or any(panels.values()):
        raise ValueError("Unused decisions")


def compare(result, label, parent, aligned, direction, library, motor):
    if result["invalid"] or result["questions"] != 7238:
        raise ValueError("Unexpected invalid response or number of questions")
    main = "self_play" if label == "selected" else label
    force = "supervised" if label == "selected" else label
    expected = parent["results"][main]
    close(result["composite"]["score"], aligned["models"][main]["eligible_original"]["composite"])
    for name, row in result["placement"].items():
        task = expected["tasks"][name]
        close(row["utility"], task["utility"])
        close(row["all_pass"] / row["questions"], task["feasible"])
        close(row["solvable"], task["solvable_count"])
    for name, row in result["science"]["tasks"].items():
        original = expected["tasks"][name]["accuracy"]
        if name == "force":
            original = aligned["models"][main]["eligible_original"]["accuracy"]
        close(row["accuracy"], original)
    for k in ("correct", "alignment", "downhill"):
        close(result["local_forces"][k], direction["scores"]["local"]["all"][force][k])
    for part in ("familiar", "reversed"):
        ref = library[part]["methods"][main]
        generated = result["library"][part]
        for a, b in [
            ("utility", "score"),
            ("passes", "pass_count"),
            ("all_pass", "all_pass"),
            ("delivery", "delivered_credit"),
        ]:
            close(generated[a], ref[b])
        block = motor["familiar"] if part == "familiar" else motor["by_mesh"]["S16-S8"]
        for method, key in ((main, "powered"), ("prescribed", "paired")):
            if key == "paired" and main != "self_play":
                continue
            ref = block["overall"][method]
            generated = (
                result[key][part]
                if key == "powered"
                else result["paired"]["motor_with_fixed_speed_answers"][part]
            )
            for a, b in [
                ("utility", "utility"),
                ("passes", "passes"),
                ("all_pass", "panels"),
                ("target_work", "credit"),
            ]:
                close(generated[a], ref[b])


def check_text(texts, family, ids, briefs):
    for text in texts:
        if exposure.prompt_key(text) in ids:
            raise ValueError(f"Evaluation text in {family}")
        if family in ("machines", "assembly", *sft.PROGRAMS):
            observation, _ = exposure.program_key(text, family)
            if observation in briefs:
                raise ValueError(f"Evaluation window in {family}")


def check_training(root, audit, ids, briefs):
    """Compare the actual user message with both complete training editions."""
    results = {}
    for name, families, schema in (
        ("sft", sft.SETS, sft.SCHEMA),
        ("preferences", preferences.SETS, preferences.SCHEMA),
    ):
        parent = sft.Parent(root / name, audit[name])
        if set(families) != set(parent.counts):
            raise ValueError("Expected full training editions")
        counts = {}
        for family in families:
            n = 0
            for batch in exposure.batches(parent, family, schema, ["prompt"]):
                texts = exposure.content(batch, "prompt", "user")
                check_text(texts, family, ids, briefs)
                n += len(texts)
            counts[family] = n
        results[name] = dict(sha256=audit[name], checked=counts, matched=0, matched_without_menus=0)
    return results


def measure(data, dest, training=None):
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(data.root):
        raise ValueError("Use a fresh output folder outside the input data")
    dest.parent.mkdir(parents=True, exist_ok=True)
    aligned = read(REPORTS / "force-sensitivity.json")
    direction = read(REPORTS / "direction.json")
    parent = read(PLACEMENT / "result.json", aligned["primary"])
    local = read(FORCE / "result.json", direction["policy_results"])
    library = read(REPORTS / "library.json")
    motor = read(REPORTS / "motor-policy.json")["results"]
    if (
        aligned["recommended"] != "self_play"
        or direction["selection"]["recommended"] != "supervised"
        or library["choice"]["recommended"] != "self_play"
        or read(REPORTS / "motor-policy.json")["choice"]["recommended"] != "self_play"
    ):
        raise ValueError("Selection changed")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".regrade-") as tmp:
        work = Path(tmp) / "exam"
        out = {"snapshot": data.sha256}
        ids = set()
        briefs = {}
        for split in ("validation", "test"):
            folder = work / split
            book = exam.create(data.root, folder, sha256=data.sha256, split=split)
            out[split] = book
            with (folder / "prompts.jsonl").open(encoding="utf8") as f:
                for line in f:
                    q = json.loads(line)
                    key = exposure.prompt_key(q["prompt"][0]["content"])
                    if (
                        key in ids
                        or key.hex() != q["id"]
                        or set(q) != {"id", "section", "task", "prompt", "choices"}
                        or set(q["prompt"][0]) != {"role", "content"}
                    ):
                        raise ValueError("Duplicate or unexpected prompt fields")
                    ids.add(key)
                    if q["section"] in sft.PROGRAMS:
                        body, menu = exposure.program_key(q["prompt"][0]["content"], q["section"])
                        if list(menu) != q["choices"] or briefs.setdefault(body, (split, menu)) != (
                            split,
                            menu,
                        ):
                            raise ValueError("One gear observation crossed splits or changed menu")
        if len(briefs) != 200:
            raise ValueError("Expected 72 validation and 128 test windows")
        out["shared_questions"] = 0
        out["programs_before_menu"] = len(briefs)
        if training:
            audit = read(training)
            if audit["parent"] != data.sha256:
                raise ValueError("Training editions cite another parent")
            out["training"] = check_training(data.root.parent, audit, ids, briefs)
        rows = out["frozen_decisions"] = {}
        for label in ("supervised", "self_play", "selected"):
            path = work / (label + ".jsonl")
            answers(data, label, parent, local, work / "test", path)
            result = grade.score(work / "test", path, sha256=out["test"]["sha256"])
            compare(result, label, parent, aligned, direction, library, motor)
            rows[label] = result
        out["scope"] = (
            "Replay of archived actions. The whole-program models used structured menus and the original brief, without the added text descriptions."
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        work.rename(dest)
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--training", type=Path, help="Complete reports/training-editions.json")
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if any(args.report.resolve().is_relative_to(x.resolve()) for x in (args.snapshot, args.dest)):
        p.error("Keep the evaluation report separate")
    report = measure(Snapshot(args.snapshot, sha256=args.sha256), args.dest, args.training)
    atomic_json(args.report, report)
    for name, r in report["frozen_decisions"].items():
        print(name, r["questions"], "responses, placement and science", r["composite"]["score"])
