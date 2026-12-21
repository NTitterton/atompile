"""Make a portable evaluation with public prompts and a separate measured answer key."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from . import ani, curriculum, machines, sft, tasks, workspace
from .atlas import referenced
from .fetch import atomic_json, digest
from .grade import FORMAT, OUTPUTS, PAPERS, SECTIONS
from .snapshot import Snapshot


def _rows(data, name, split, columns=None):
    for batch in data.batches(name, split, columns=columns, batch_size=512):
        for row in batch.to_pylist():
            if "split" in row and row["split"] != split:
                raise ValueError(f"Different split in {name}")
            yield row


def _question(section, task, group, text, choices, **key):
    uid = tasks.fingerprint(text)
    if not text.strip() or "<|" in text or len(choices) < 2 or len(set(choices)) != len(choices):
        raise ValueError("Invalid exam prompt or menu")
    return (
        dict(
            id=uid,
            section=section,
            task=task,
            prompt=[dict(role="user", content=text)],
            choices=list(choices),
        ),
        dict(id=uid, group=group, **key),
    )


def _matched(data, split):
    widths = {"species": 4, "population": 2, "force": 6}
    blocks = defaultdict(list)
    for r, k in zip(
        _rows(data, "matched_questions", split), _rows(data, "matched_keys", split), strict=True
    ):
        name = r["task"]
        if (
            name not in widths
            or k["task"] != name
            or r["id"] != k["id"]
            or r["choices"] != list("ABCDEF"[: widths[name]])
            or k["answer"] not in r["choices"]
            or tasks.split_for(k["group"]) != split
        ):
            raise ValueError("Unmatched question and key")
        question, key = _question(
            "science",
            name,
            k["group"],
            r["prompt"][0]["content"],
            r["choices"],
            answer=k["answer"],
            referenced=k["referenced"],
            corrected=k["corrected"],
        )
        if question != dict(r, section="science"):
            raise ValueError("Changed public question")
        blocks[name, k["block"]].append(k["answer"])
        yield question, key
    if {name for name, _ in blocks} != set(widths) or any(
        sorted(answers) != list("ABCDEF"[: widths[name]]) for (name, _), answers in blocks.items()
    ):
        raise ValueError("Incomplete matched blocks")


def _labels(data, split):
    if "matched_questions" in data.counts:
        yield from _matched(data, split)
        return
    # The frozen test questions predate the ANI-2x alignment. IDs depend only on the text.
    sources = ["continuation_science"]
    if split == "validation":
        sources.insert(0, "trial_science")
    labels = {}
    for r in _rows(data, "ani_force_labels", split):
        if r["collection"] not in sources:
            continue
        if r["id"] in labels or not r["eligible"]:
            raise ValueError("Unexpected duplicate or ineligible held-out ANI label")
        labels[r["id"]] = r
    for name in sources:
        for row in _rows(data, name, split):
            ex = tasks.Example.read(row)
            if ex.task not in sft.SCIENCE or tasks.split_for(ex.group) != split:
                raise ValueError("Wrong science task or composition")
            label = labels.pop(ex.id, None)
            answer = ex.answer
            if ex.task == "force" and ex.source == "ani2x":
                if (
                    not label
                    or label["collection"] != name
                    or label["stored_answer"] != answer
                    or label["reference_answer"] not in ex.actions
                    or (label["source_row"],) != ex.source_rows
                    or label["center"] != json.loads(ex.details)["center"]
                ):
                    raise ValueError("Unmatched ANI-2x reference")
                answer = label["reference_answer"]
            elif label:
                raise ValueError("Unexpected reference correction")
            yield _question(
                "science",
                ex.task,
                ex.group,
                ex.prompt,
                ex.actions,
                answer=answer,
                referenced=bool(label),
                corrected=answer != ex.answer,
            )
    if labels:
        raise ValueError("Unused held-out force label")


def _local(data, split):
    for row in _rows(data, "force_local", split):
        ex = tasks.Example.read(row)
        if ex.task != "force_local" or ex.source == "ani2x" or tasks.split_for(ex.group) != split:
            raise ValueError("Unexpected local direction example")
        alignment = json.loads(ex.details)["alignment"]
        if (
            ex.actions != tuple("ABCDEF")
            or len(alignment) != 6
            or any(abs(alignment[i] + alignment[i + 1]) > 1e-10 for i in (0, 2, 4))
            or not math.isclose(sum(v * v for v in alignment), 2, rel_tol=1e-8)
            or alignment[ex.actions.index(ex.answer)] != max(alignment)
        ):
            raise ValueError("Wrong body-frame force key")
        yield _question(
            "local_forces",
            ex.task,
            ex.group,
            ex.prompt,
            ex.actions,
            answer=ex.answer,
            alignment=alignment,
        )


def _dump(stream, value):
    print(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False), file=stream
    )


def _placement_utilities(values):
    """Remove CPU-dependent last bits only in the portable evaluation key."""
    saved = [round(v, 12) or 0.0 for v in values]
    # Rounding is monotone. A newly merged pair would change the choice ordering.
    if not all(map(math.isfinite, values)) or len(set(saved)) != len(set(values)):
        raise ValueError("Cannot preserve placement utility ordering in the evaluation key")
    return saved


def _measure(split):
    """Use the original payoff functions in a clean copy of the placement workspace."""
    from nanollm.posttrain.moving_arena import game_for

    folder = Path(".local/trial")
    with Path("payoffs.jsonl").open("x", encoding="utf-8") as output:
        for name in machines.PLACEMENTS:
            for ex in curriculum.examples([folder / name / f"{split}.parquet"]):
                table = game_for(ex)
                if (
                    ex.split != split
                    or ex.task != name
                    or table.actions != ex.actions
                    or table.teacher != ex.answer
                ):
                    raise ValueError("Placement actions or nominal teacher changed")
                pair = _question(
                    "placement",
                    name,
                    ex.group,
                    ex.prompt,
                    ex.actions,
                    utility=_placement_utilities(table.robust.tolist()),
                    trials=table.feasible.shape[1],
                    passes=table.feasible.sum(axis=1).tolist(),
                )
                _dump(output, pair)


def _placement(data, split, scratch):
    # The pinned simulator opens its tables relative to the working directory.
    # Isolate that directory and the simulator's process-wide caches.
    root = scratch / "placement"
    workspace.restore(data.root, root, machines.PLACEMENTS, (split,), sha256=data.sha256)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from atompile.exam import _measure; _measure(sys.argv[2])"
    )
    package = Path(__file__).resolve().parents[1]
    output = subprocess.run(
        [sys.executable, "-I", "-c", code, str(package), split],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if output.returncode:
        raise RuntimeError(f"Could not reconstruct placement rewards\n{output.stderr[-800:]}")
    with (root / "payoffs.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def _trial(r, q, powered):
    if powered:
        from nanollm.library.motor_score import grade

        v = grade(r, SimpleNamespace(goal=q["goal"], support=q["support_nn"]))
        if v["admissible"] != r["admissible"] or v["credit"] != r["credit"]:
            raise ValueError("Motor acceptance or delivered work changed")
        return v["utility"], v["admissible"], v["credit"]
    return r["utility"], r["admissible"], r["delivery_fraction"] if r["admissible"] else 0.0


def _opportunities(data, section, split, prompts):
    """Recover utilities from all four ordinary trials. Exclude probes and step repeats."""
    powered = section == "powered"
    scores = {}
    outcomes = defaultdict(dict)
    for suffix in ("scores", "motion"):
        for r in _rows(data, section + "_" + suffix, split):
            uid, j = r["request_id"], r["candidate"]
            if uid not in prompts or type(j) is not int or j < 0:
                raise ValueError("Unexpected request or candidate")
            q = prompts[uid]
            if j >= 16 and not powered and split == "test":
                # Extra off-menu baselines are never legal answers.
                if r.get("in_library") or r["codes"] in q["programs"]:
                    raise ValueError("Unidentified off-menu baseline")
                continue
            if (
                j >= 16
                or r["codes"] != q["programs"][j]
                or r["window_id"] != q["window_id"]
                or r["pair"] != q["pair"]
            ):
                raise ValueError("Program or installation mismatch")
            key = uid, j
            if suffix == "scores":
                if not r["in_library"] or key in scores:
                    raise ValueError("Unexpected or repeated program score")
                scores[key] = r["utility"]
                continue
            if powered and r["refined"]:
                continue
            challenge = r["challenge"]
            if challenge not in range(4) or challenge in outcomes[key]:
                raise ValueError("Unexpected or repeated trial")
            outcomes[key][challenge] = _trial(r, q, powered)
    expected = {(uid, j) for uid in prompts for j in range(16)}
    if set(scores) != expected or set(outcomes) != expected:
        raise ValueError("Incomplete operating panel")
    for uid in prompts:
        utilities, passes, work = [], [], []
        for j in range(16):
            tests = outcomes[uid, j]
            if set(tests) != set(range(4)):
                raise ValueError("Incomplete trial panel")
            v, ok, w = zip(*(tests[i] for i in range(4)), strict=True)
            robust = 0.25 * v[0] + 0.25 * sum(v) / 4 + 0.5 * min(v)
            if (
                not math.isclose(robust, scores[uid, j], rel_tol=0, abs_tol=1e-12)
                or not -1 <= robust <= 1.000001
            ):
                raise ValueError("Robust utility differs from physical trials")
            utilities.append(scores[uid, j])
            passes.append(sum(ok))
            work.append(math.fsum(w) / 4)
        yield uid, dict(utility=utilities, trials=4, passes=passes, work=work)


def _programs(data, section, split, shared):
    legend = sft.cuts_for(
        _rows(data, "assembly_parts", "reference", ["part", "edit", "operations"])
    )
    prompts = {}
    for q in _rows(data, section + "_prompts", split):
        uid = q["request_id"]
        if uid in prompts or any(
            q[k] is not None for k in ("target", "target_utility", "target_index")
        ):
            raise ValueError("Repeated or labeled evaluation request")
        if shared.setdefault(uid, q) != q:
            raise ValueError("Different paired prompt or available programs")
        prompts[uid] = q
    if len(shared) != len(prompts):
        raise ValueError("Incomplete paired prompt set")
    for uid, values in _opportunities(data, section, split, prompts):
        q = prompts[uid]
        text = sft.program_prompt(q, legend, powered=section == "powered")
        yield _question(
            section,
            "assembly",
            q["pair"],
            text,
            [" ".join(p) for p in q["programs"]],
            request_id=uid,
            **values,
        )


def create(snapshot, dest, *, split="validation", sections=SECTIONS, sha256=None):
    if split not in ("validation", "test") or not sections or set(sections) - set(SECTIONS):
        raise ValueError("Choose validation or test and one or more known sections")
    if dest.is_symlink() or dest.exists():
        raise FileExistsError("Choose a new exam directory")
    data = Snapshot(snapshot, sha256=sha256)
    if "matched_questions" in data.counts:
        if tuple(sections) == SECTIONS:
            sections = ("science",)
        elif set(sections) != {"science"}:
            raise ValueError("Matched Science provides the science section only")
    if dest.resolve().is_relative_to(data.root):
        raise ValueError("Keep the exam outside the parent snapshot")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".exam-") as directory:
        scratch = Path(directory)
        folder = scratch / "exam"
        folder.mkdir()
        pairs, shared = {}, {}
        counts = Counter()
        for name in SECTIONS:
            if name not in sections:
                continue
            if name == "placement":
                rows = _placement(data, split, scratch)
            elif name == "science":
                rows = _labels(data, split)
            elif name == "local_forces":
                rows = _local(data, split)
            else:
                rows = _programs(data, name, split, shared)
            for question, key in rows:
                uid = question["id"]
                if uid in pairs or key["id"] != uid:
                    raise ValueError("Ambiguous exam prompt")
                pairs[uid] = question, key
                counts[name] += 1
            if not counts[name]:
                raise ValueError("Empty exam section")
        with (
            (folder / "prompts.jsonl").open("x", encoding="utf-8") as questions,
            (folder / "key.jsonl").open("x", encoding="utf-8") as keys,
        ):
            for uid in sorted(pairs):
                prompt, key = pairs[uid]
                _dump(questions, prompt)
                _dump(keys, key)
        for source in PAPERS:
            path = "provenance/" + source
            if path not in data.files:
                raise ValueError("Missing credits")
            shutil.copyfile(referenced(data.root, data.files, path), folder / source)
        atomic_json(folder / "force-reference.json", asdict(ani.PAPER))
        summary = dict(
            format=FORMAT,
            snapshot=data.sha256,
            split=split,
            questions=len(pairs),
            sections=dict(counts),
            aligned=sum(k.get("referenced", False) for _, k in pairs.values()),
            changed=sum(k.get("corrected", False) for _, k in pairs.values()),
            files={name: digest(folder / name) for name in OUTPUTS},
        )
        atomic_json(folder / "exam.json", summary)
        if dest.is_symlink() or dest.exists():
            raise FileExistsError(dest)
        folder.rename(dest)
    return dict(**summary, sha256=digest(dest / "exam.json"))
