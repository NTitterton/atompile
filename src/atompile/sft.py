"""Train-only conversational prompt and completion pairs derived from a verified parent."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears.tournament import fingerprint

from . import ani, curriculum, machines, release, tasks
from .atlas import referenced
from .fetch import atomic_json, digest
from .resources import CARDS

PROGRAMS = ("library", "powered")
SETS = ("machines", "science", "local_forces", "revisions", *PROGRAMS)
SCIENCE = {
    "species",
    "force",
    "angle",
    "shell",
    "energy",
    "density",
    "phonon",
    "population",
    "vibration",
}
TRAIN = {"science": "tasks_aligned", "local_forces": "force_local", "revisions": "drive_revisions"}
PARTS = "data/assembly_parts/reference/assembly_parts-reference.parquet"
PREFIX = "provenance/"
LABELS = PREFIX + "tasks_aligned.json"
TEXT = pa.string()
CHAT = pa.list_(pa.struct(dict(role=TEXT, content=TEXT)))
SCHEMA = pa.schema(dict(id=TEXT, task=TEXT, group=TEXT, source=TEXT, prompt=CHAT, completion=CHAT))
CHUNK = 25_000


class Parent:
    def __init__(self, root, sha256):
        self.root = root
        path = root / "manifest.json"
        self.sha256 = digest(path)
        if sha256 and self.sha256 != sha256:
            raise ValueError("Different parent manifest")
        data = json.loads(path.read_bytes())
        self.files = data["files"]
        self.counts = data["counts"]
        self.used = {}

    def path(self, key):
        if (
            key not in self.files
            or Path(key).as_posix() != key
            or ".." in Path(key).parts
            or Path(key).is_absolute()
        ):
            raise ValueError(f"Missing or invalid source {key}")
        p = referenced(self.root, self.files, key)
        if p.resolve() != self.root.resolve() / key:
            raise ValueError(f"Redirected source {key}")
        self.used[key] = self.files[key]["sha256"]
        return p

    def inputs(self, name):
        """Read only train tables. Cross-check both the logical and physical split."""
        subset = []
        n = 0
        for key, info in sorted(self.files.items()):
            if info.get("config") != name or info["split"] != "train":
                continue
            if Path(key).parent != Path("data", name, "train") or Path(key).suffix != ".parquet":
                raise ValueError(f"Different training split in {key}")
            file = self.path(key)
            table = pq.ParquetFile(file)
            if info["rows"] != table.metadata.num_rows or not info["rows"]:
                raise ValueError(f"Different row count in {key}")
            n += info["rows"]
            subset.append(file)
        if not n or n != self.counts[name]["train"]:
            raise ValueError(f"Missing training examples in {name}")
        return subset


def conversation(parent_id, task, group, source, text, answer):
    if (
        not text.strip()
        or "<|" in text
        or not re.fullmatch(r"[A-Z]|\d{3}(?: \d{3}){4}|\d{3}", answer, re.ASCII)
        or (task == "assembly") != (len(answer.split()) == 5)
        or (task in SCIENCE or task == "force_local") != (len(answer) == 1)
    ):
        raise ValueError("Unexpected prompt or completion")
    return dict(
        id=parent_id,
        task=task,
        group=group,
        source=source,
        prompt=[dict(role="user", content=text)],
        completion=[dict(role="assistant", content=answer)],
    )


def single(q, family, parents=None):
    if q.split != "train":
        raise ValueError("Only supervision is permitted")
    if family == "revisions":
        info = json.loads(q.details)
        if q.task != "drive_revision" or info["parent"] not in parents or q.answer in info["codes"]:
            raise ValueError("Invalid revision teacher")
    else:
        if not q.group.startswith("composition/") or tasks.split_for(q.group) != "train":
            raise ValueError("Unexpected composition split")
        if family == "local_forces":
            if q.task != "force_local" or q.source == "ani2x":
                raise ValueError("Unexpected local force task")
        elif family != "science" or q.task not in SCIENCE:
            raise ValueError("Unexpected science task")
        elif q.source == "ani2x" and q.task == "force":
            info = json.loads(q.details)
            if info.get("reference_doi") != ani.PAPER.version or "reference_center" not in info:
                raise ValueError("Missing ANI-2x label alignment")
    return conversation(q.id, q.task, q.group, q.source, q.prompt, q.answer)


def cuts_for(parts):
    result = {}
    for r in parts:
        k = (r["part"], r["edit"])
        if k in result or not all(re.fullmatch(r"[a-z]+[-+]", op) for op in r["operations"]):
            raise ValueError("Inconsistent rotor legend")
        result[k] = ",".join(r["operations"]) or "intact"
    return result


def assembly_prompt(text, pair, menus, legend):
    a, b = pair.split("-")
    lines = []
    for role, part, codes in zip(("Driver", "Follower"), (a, b), menus[:2], strict=True):
        choices = [code + "=" + legend[part, int(code[1:])] for code in codes]
        lines.append(f"{role} cuts on {part}\n" + " ".join(choices))
    text += (
        "\n"
        + "\n".join(lines)
        + "\nReturn five space-separated codes in field order. Keep all leading zeros."
    )
    return text


def machine(row, legend):
    """Make the implicit five independent menus explicit for a text-only learner."""
    text = row["prompt"]
    labels = row["target"]
    menus = row["legal_codes"]
    if (
        row["split"] != "train"
        or not labels
        or any(code not in menu for code, menu in zip(labels, menus, strict=True))
    ):
        raise ValueError("Unlabelled or illegal machine target")
    task = row["task"]
    if task == "assembly":
        text = assembly_prompt(text, row["group"].removeprefix("assembly/"), menus, legend)
    elif task not in machines.PLACEMENTS:
        raise ValueError("Unexpected machine task")
    return conversation(
        row["id"],
        task,
        row["group"],
        "nanotube" if task == "bearing" else "moore",
        text,
        " ".join(labels),
    )


def program_prompt(row, legend, *, powered):
    """Use the same menu and boundary condition in imitation and preference training."""
    text = assembly_prompt(row["prompt"], row["pair"], row["legal_codes"], legend)
    choices = row["programs"]
    if (
        len(choices) != 16
        or len({tuple(v) for v in choices}) != 16
        or len(row["legal_codes"]) != 5
        or not row["prompt"].strip()
        or "<|" in row["prompt"]
        or any(
            len(v) != 5
            or any(
                code not in row["legal_codes"][j] or not re.fullmatch(rf"{j}[0-9]{{2}}", code)
                for j, code in enumerate(v)
            )
            for v in choices
        )
    ):
        raise ValueError("Incomplete, repeated or illegal library program")
    if powered:
        condition = (
            "The speed above is a target. The center measurement used prescribed speed. "
            "In service the input receives constant torque and the output moves on a "
            "100 N/m spring with damping ratio 0.3. Consider steady operation and "
            "starting from rest in reverse under mounting error."
        )
    else:
        condition = (
            "The driver maintains the requested speed with both shaft positions fixed. "
            "Consider nominal operation, mounting errors and a faster overloaded run."
        )
    return (
        text
        + "\n"
        + condition
        + "\nChoose one complete program from this list.\n"
        + "\n".join(" ".join(v) for v in choices)
    )


def complete_programs(parent, family):
    from . import library

    def inputs(which, schema):
        for path in parent.inputs(family + "_" + which):
            table = pq.ParquetFile(path)
            if table.schema_arrow != schema:
                raise ValueError("Changed program table")
            for batch in table.iter_batches(batch_size=1024):
                for r in batch.to_pylist():
                    if r["split"] != "train":
                        raise ValueError("Unexpected non-training program")
                    yield r

    legend = cuts_for(
        pq.ParquetFile(parent.path(PARTS)).read(columns=["part", "edit", "operations"]).to_pylist()
    )
    scores = {}
    for s in inputs("scores", library.SCORE):
        i = s["candidate"]
        uid = s["request_id"], i
        if (
            not s["in_library"]
            or not 0 <= i < 16
            or uid in scores
            or s["chosen_by"] is not None
            or not -1 <= s["utility"] <= 1.000001
        ):
            raise ValueError("Missing or repeated whole-program label")
        scores[uid] = s
    for q in inputs("prompts", library.PROMPT):
        key = q["request_id"]
        text = program_prompt(q, legend, powered=family == "powered")
        utilities = []
        for i, codes in enumerate(q["programs"]):
            row = scores.pop((key, i), None)
            if (
                not row
                or row["window_id"] != q["window_id"]
                or row["pair"] != q["pair"]
                or row["codes"] != codes
            ):
                raise ValueError("Wrong teacher window or program")
            utilities.append(row["utility"])
        j = max(range(16), key=utilities.__getitem__)
        if (
            q["target_index"] != j
            or q["target_utility"] != utilities[j]
            or q["target"] != q["programs"][j]
        ):
            raise ValueError("Teacher failed to maximize the measured reward")
        yield conversation(
            fingerprint([family, key]),
            "assembly",
            "assembly/" + q["pair"],
            "moore",
            text,
            " ".join(q["target"]),
        )
    if scores:
        raise ValueError("Unmatched library training scores")


def rows(parent, family):
    if family in PROGRAMS:
        yield from complete_programs(parent, family)
        return
    if family == "machines":
        for k in (
            PARTS,
            PREFIX + "assembly.json",
            PREFIX + "assembly-inputs/supervision.parquet",
            PREFIX + "assembly-inputs/supervision.json",
            *(PREFIX + f"briefs/{task}-train.json" for task in machines.PLACEMENTS),
        ):
            parent.path(k)
        parent.inputs("design")
        parent.inputs("assembly_prompts")
        parts = (
            pq.ParquetFile(parent.root / PARTS)
            .read(columns=["part", "edit", "operations"])
            .to_pylist()
        )
        legend = cuts_for(parts)
        examples = list(machines.instructions(parent.root, "train"))
        machines.audit(examples, "train", set(), {})
        if len(examples) != sum(parent.counts[k]["train"] for k in ("design", "assembly_prompts")):
            raise ValueError("Missing original design examples")
        for row in examples:
            yield machine(row, legend)
        return
    inputs = parent.inputs(TRAIN[family])
    parents = None
    if family == "science":
        record = json.loads(parent.path(LABELS).read_bytes())
        if (
            record["counts"]["train"]["retained"] != parent.counts["tasks_aligned"]["train"]
            or record["corrections"] != parent.files[PREFIX + "ani_force_labels.json"]["sha256"]
        ):
            raise ValueError("Invalid aligned question receipt")
    if family == "revisions":
        drivers = parent.path("data/design/train/drive.parquet")
        parents = {
            e.id for e in curriculum.examples([drivers]) if e.task == "drive" and e.split == "train"
        }
    for ex in curriculum.examples(inputs):
        yield single(ex, family, parents)


def export(package, parent, family, scratch, seen):
    iterator = iter(rows(parent, family))
    tasks_seen, sources = Counter(), Counter()
    shard = 0
    while batch := list(islice(iterator, CHUNK)):
        for row in batch:
            key = bytes.fromhex(row["id"])
            if len(key) != 32 or key in seen:
                raise ValueError("Repeated training input")
            seen.add(key)
            tasks_seen[row["task"]] += 1
            sources[row["source"]] += 1
        path = scratch / f"{family}-{shard:04}.parquet"
        data = pa.Table.from_pylist(batch, schema=SCHEMA)
        pq.write_table(data, path, compression="zstd", compression_level=6, row_group_size=2048)
        if not pq.ParquetFile(path).read(use_threads=False).equals(data):
            raise ValueError("Changed conversation during encoding")
        package.table(family, "train", path, rows=len(batch))
        path.unlink()
        shard += 1
    if not shard:
        raise ValueError("Empty supervision set")
    return dict(tasks=dict(sorted(tasks_seen.items())), sources=dict(sorted(sources.items())))


def build(source, dest, *, sha256=None, card=CARDS / "sft.md", families=SETS):
    """A distinct training snapshot with no play, validation or test completions."""
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Keep the training edition outside its parent")
    if not families or len(set(families)) != len(families) or set(families).difference(SETS):
        raise ValueError("Choose one or more distinct supervision sets")
    parent = Parent(source, sha256)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(dest.parent).free < 2_000_000_000:
        raise ValueError("Insufficient space to write the training snapshot")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".sft-") as temp:
        staging = Path(temp)
        package = release.Package(staging / "sft", link_large=False)
        stats = {}
        seen = set()
        for family in SETS:
            if family in families:
                stats[family] = export(package, parent, family, staging, seen)
        notices = [PREFIX + "catalog.json", PREFIX + "Diamond_Machine_Parts.LICENSE"]
        if "science" in families:
            notices += [LABELS, PREFIX + "ani_force_labels.json"]
        for k in notices:
            package.add(parent.path(k), k, sha256=parent.used[k])
        meta = dict(
            version="atompile-sft-v1",
            parent=parent.sha256,
            inputs=parent.used,
            groups=stats,
            ani_correction=asdict(ani.PAPER) if "science" in families else None,
        )
        atomic_json(staging / "edition.json", meta)
        package.add(staging / "edition.json", PREFIX + "edition.json")
        manifest = package.finish(
            card, "AtomPile SFT", next(iter(stats)), {"PARENT": parent.sha256}
        )
        report = dict(
            sha256=digest(package.path / "manifest.json"),
            parent=parent.sha256,
            rows=len(seen),
            tasks={f: v["tasks"] for f, v in stats.items()},
            counts=manifest["counts"],
            bytes=sum(v["bytes"] for v in manifest["files"].values())
            + sum((package.path / name).stat().st_size for name in ("README.md", "manifest.json")),
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        package.path.rename(dest)
    return report
