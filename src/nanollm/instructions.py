"""Generate assistant examples from group-disjoint reference assemblies and shaft briefs."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from .catalog import SPLITS, shafts, split_for
from .prompts import ATOM_SYSTEM, BRIEF_SYSTEM, brief_json, site_prompt

# Hold out whole CAD folders, including related gripper variants.
DEV = {"Belt Drive", "Bi-Stable Switch", "Scotch Yoke", "Universal Joint 1"}
TEST = {
    "SRG train",
    "XYZ Rods",
    "Three Finger Gripper Revit",
    "Three finger Gripper",
    "Two finger Gripper",
    "Classic Hydrocarbon Bearing",
    "Compliant Spring 1",
}
TEMPLATES = {
    "train": (
        "Choose a sleeve for {s}. The side load is {l} nN. I want {g}.",
        "I need a {s} bearing, {l} nN, {g}.",
        "Design around {s} with {g} at {l} nN.",
        "Can you give me {g} for a {s} shaft supporting {l} nN?",
        "{s} shaft / {l} nN / {g}",
        "Build me a bearing with {g}. My shaft is {s} and the radial load is {l} nN.",
    ),
    "validation": ("Specify a sleeve with {g} for {s} under {l} nN.",),
    "test": (
        "At {l} nN, fit {s} with a sleeve. Prioritize {g}.",
        "Bearing request, {s}. Choose {g} while supporting {l} nN.",
    ),
}
PRIORITIES = {
    "light": ("low mass", "fewer atoms", "a light sleeve", "the fewest sleeve atoms"),
    "smooth": (
        "smooth rotation",
        "low torque",
        "minimal torque ripple",
        "the smallest peak torque",
    ),
}


def record(task, source, system, prompt, answer):
    return {
        "task": task,
        "source": source,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
    }


def requests(rng):
    for t in shafts():
        split = split_for(t)
        forms = [
            f"({t.n},{t.n if t.kind == 'A' else 0})",
            t.key,
            f"{'armchair' if t.kind == 'A' else 'zigzag'} n={t.n}",
        ]
        for goal, phrases in PRIORITIES.items():
            for load in (1, 1.5, 2, 4, 6, 8):
                for shape in rng.sample(forms, 3 if split == "train" else 1):
                    prompt = rng.choice(TEMPLATES[split]).format(
                        s=shape, l=load, g=rng.choice(phrases)
                    )
                    yield (
                        split,
                        record("brief", t.key, BRIEF_SYSTEM, prompt, brief_json(t.key, load, goal)),
                    )


def sites(path: Path, rng):
    file = pq.ParquetFile(path)
    groups = defaultdict(list)
    for batch in file.iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        if row["elements"] != [1, 6] or row["n_placeholders"] or row["unusual_edge_count"]:
            continue
        folder = row["source_path"].split("/")[0]
        split = "validation" if folder in DEV else "test" if folder in TEST else "train"
        z = np.array(row["atomic_numbers"])
        xyz = np.array(row["positions_angstrom"])
        degree = np.bincount(
            np.asarray(row["bond_index"], dtype=np.int64).ravel(), minlength=len(z)
        )
        tree = cKDTree(xyz)
        for el, count, code in [(1, 1, "H1"), (6, 3, "C3"), (6, 4, "C4")]:
            pool = np.flatnonzero((z == el) & (degree == count)).tolist()
            chosen = rng.sample(pool, min(128, len(pool)))
            if not chosen:
                continue
            distances, indices = tree.query(xyz[chosen], k=6)
            for idx, dist, near in zip(chosen, distances, indices, strict=True):
                if idx != near[0] or dist[1] < 0.75:
                    continue
                prompt = site_prompt(np.where(z[near[1:]] == 6, "C", "H"), dist[1:])
                groups[split, code].append(
                    record("site", f"{row['id']}#{idx}", ATOM_SYSTEM, prompt, code)
                )
    used = set()
    for split in SPLITS:
        limit = 288 if split == "train" else 40
        for code in ("H1", "C3", "C4"):
            pool = groups[split, code]
            rng.shuffle(pool)
            kept = 0
            for r in pool:
                prompt = r["messages"][1]["content"]
                if prompt in used:
                    continue
                used.add(prompt)
                yield split, r
                kept += 1
                if kept == limit:
                    break
            if kept < limit:
                raise ValueError(f"Insufficient unique sites in {split} for {code}")


def make_instructions(dest: Path):
    rng = random.Random(112)
    data = defaultdict(list)
    for task in (requests(rng), sites(dest / "reference.parquet", rng)):
        for split, r in task:
            data[split].append(r)
    root = dest / "instructions"
    root.mkdir(parents=True, exist_ok=True)
    for split, rows in data.items():
        print(split, Counter(r["task"] for r in rows), flush=True)
        rng.shuffle(rows)
        name = "valid" if split == "validation" else split
        with (root / f"{name}.jsonl").open("w") as f:
            for r in rows:
                print(json.dumps(r, ensure_ascii=False), file=f)
