"""Export placement targets that work in all sampled conditions, using training rows only."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from contextlib import chdir, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile import machines, release, sft, workspace
from atompile.atlas import referenced
from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm.gears import bank, kinetic, moving
from nanollm.posttrain import arena, moving_arena

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "cards/robust.md"
TASKS = machines.PLACEMENTS
TEXT = pa.string()
PAIR = pa.schema(
    dict(
        id=TEXT,
        task=TEXT,
        group=TEXT,
        prompt=sft.CHAT,
        chosen=sft.CHAT,
        rejected=sft.CHAT,
        challenges=pa.int16(),
        chosen_passes=pa.int16(),
        rejected_passes=pa.int16(),
        chosen_utility=pa.float32(),
        rejected_utility=pa.float32(),
    )
)
GRID = pa.schema(
    dict(
        id=TEXT,
        task=TEXT,
        group=TEXT,
        prompt=TEXT,
        details=TEXT,
        legal_codes=pa.list_(TEXT),
        conditions=pa.int16(),
        nominal_column=pa.int16(),
        nominal_target=TEXT,
        robust_target=TEXT,
        pass_masks=pa.list_(pa.uint64()),
        values=pa.list_(pa.float32()),
    )
)
SCHEMAS = dict(grids=GRID, supervised=sft.SCHEMA, contrasts=PAIR)


def conditions():
    return dict(
        bearing=dict(
            fields=["register_drift_angstrom", "overload"],
            rows=[[x, y] for x in (0, 0.35) for y in (0, 1)],
        ),
        gear=dict(
            fields=["spacing_error_sign", "axial_error_sign", "load_index_offset"],
            rows=arena.STRESS.T.tolist(),
            loads_pn_nm=bank.SIGNED,
        ),
        drive=dict(
            fields=["span_index_offset", "axial_index_offset", "load_index_offset", "toggle_pitch"],
            rows=kinetic.OFFSETS.T.tolist(),
            loads_pn_nm=moving.LOADS,
            pitch_ps=moving.SPEEDS,
        ),
    )


def clear_caches():
    for f in (
        arena.grid_for,
        arena.measured,
        arena.sleeve_metrics,
        arena.bearing_bank,
        moving_arena.recorded,
    ):
        f.cache_clear()


@contextmanager
def train_only(data, folder):
    """The full workspace mapping also contains play requests. Copy only train inputs."""
    sources = {}
    for key, local in workspace.mapping(TASKS, ("train",)).items():
        if not key.startswith("data/") or "/play/" in key:
            continue
        row = data.files[key]
        if row["split"] != "train" and (row["config"], row["split"]) != ("cad", "reference"):
            raise ValueError("Unexpected split")
        dest = folder / local
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(referenced(data.root, data.files, key), dest)
        if digest(dest) != row["sha256"]:
            raise ValueError("Inputs changed while copying")
        sources[key] = row["sha256"]
    if {data.files[k]["config"] for k in sources} != {
        "cad",
        "gear_loads",
        "gear_moving",
        "bearings",
        "design",
    }:
        raise ValueError("Unexpected input set")
    clear_caches()
    try:
        with chdir(folder):
            yield sources
    finally:
        clear_caches()


def make(ex, game):
    """Favor the highest league utility subject to passing every stress. Keep exact ties in menu order."""
    if (
        ex.split != "train"
        or ex.task not in TASKS
        or ex.answer != game.teacher
        or ex.actions != game.actions
        or game.feasible.dtype != np.bool_
        or not 1 <= game.scenario.shape[1] <= 63
    ):
        raise ValueError("Wrong role, label or action menu")
    menu = game.actions
    count = game.scenario.shape[1]
    passing = game.feasible.all(axis=1)
    mask = game.feasible.astype(np.uint64) @ (np.uint64(1) << np.arange(count, dtype=np.uint64))
    nominal = menu.index(ex.answer)
    best = int(np.argmax(np.where(passing, game.robust, -np.inf))) if passing.any() else None
    code = menu[best] if best is not None else None
    grid = dict(
        id=ex.id,
        task=ex.task,
        group=ex.group,
        prompt=ex.prompt,
        details=ex.details,
        legal_codes=list(menu),
        conditions=count,
        nominal_column=game.center,
        nominal_target=ex.answer,
        robust_target=code,
        pass_masks=mask.tolist(),
        values=game.scenario.astype(np.float32).ravel(),
    )
    if best is None:
        return grid, None, None
    row = machines.encode(ex, "train")
    chosen = sft.machine(dict(row, target=[code]), None)
    if passing[nominal]:
        return grid, chosen, None
    if game.robust[best] <= game.robust[nominal] or not game.feasible[nominal, game.center]:
        raise ValueError("Not a strict preference between nominal successes")
    pair = dict(
        id=ex.id,
        task=ex.task,
        group=ex.group,
        prompt=chosen["prompt"],
        chosen=chosen["completion"],
        rejected=sft.machine(row, None)["completion"],
        challenges=count,
        chosen_passes=count,
        rejected_passes=int(game.feasible[nominal].sum()),
        chosen_utility=float(game.robust[best]),
        rejected_utility=float(game.robust[nominal]),
    )
    return grid, chosen, pair


def rows(data, sources):
    # Read only the three supervision files copied from data/design/train.
    # The play files intentionally retain an internal label of 'train', so checking
    # just that label would be insufficient.
    seen = set()
    tasks = Counter()
    for task in TASKS:
        key = f"data/design/train/{task}.parquet"
        path = Path(".local/trial") / task / "train.parquet"
        if digest(path) != sources[key]:
            raise ValueError("Unexpected brief file")
        for ex in examples([path]):
            if ex.task != task or ex.id in seen:
                raise ValueError("Wrong or repeated brief")
            seen.add(ex.id)
            tasks[task] += 1
            yield make(ex, moving_arena.game_for(ex))
        if tasks[task] != data.files[key]["rows"]:
            raise ValueError("Missing brief")
        print(task, tasks[task], flush=True)
    if len(seen) != data.counts["design"]["train"]:
        raise ValueError("Incomplete training records")


def tables(data, scratch):
    from contextlib import ExitStack

    batches = {k: [] for k in SCHEMAS}
    counts = {k: Counter() for k in TASKS}
    with train_only(data, scratch / "workspace") as inputs, ExitStack() as stack:
        files = {
            k: stack.enter_context(
                pq.ParquetWriter(
                    scratch / (k + ".parquet"),
                    schema=schema,
                    compression="zstd",
                    compression_level=6,
                )
            )
            for k, schema in SCHEMAS.items()
        }
        for values in rows(data, inputs):
            grid, chosen, pair = values
            stat = counts[grid["task"]]
            stat.update(
                requests=1,
                actions=len(grid["legal_codes"]),
                checks=len(grid["values"]),
                all_pass=int(chosen is not None),
                nominal_fails=int(pair is not None),
                changed=int(chosen is not None and grid["robust_target"] != grid["nominal_target"]),
            )
            for k, v in zip(SCHEMAS, values, strict=True):
                if v is None:
                    continue
                batches[k].append(v)
                if len(batches[k]) == 128:
                    files[k].write_table(pa.Table.from_pylist(batches[k], schema=SCHEMAS[k]))
                    batches[k].clear()
        for k, left in batches.items():
            if left:
                files[k].write_table(pa.Table.from_pylist(left, schema=SCHEMAS[k]))
    return dict(parent=data.sha256, inputs=inputs, counts=counts, conditions=conditions())


def build(data, dest):
    out = dest.resolve()
    if out.is_relative_to(data.root) or dest.exists() or dest.is_symlink():
        raise ValueError("Use a new destination outside the Machines dataset")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as work:
        scratch = Path(work)
        note = tables(data, scratch)
        package = release.Package(scratch / "release", link_large=False)
        counts = note["counts"].values()
        for k, field in (
            ("supervised", "all_pass"),
            ("contrasts", "nominal_fails"),
            ("grids", "requests"),
        ):
            package.table(
                k, "train", scratch / (k + ".parquet"), rows=sum(r[field] for r in counts)
            )
        for name in ("Diamond_Machine_Parts.LICENSE", "catalog.json", "objects.csv"):
            key = "provenance/" + name
            package.add(
                referenced(data.root, data.files, key), key, sha256=data.files[key]["sha256"]
            )
        receipt = scratch / "labels.json"
        atomic_json(receipt, note)
        package.add(receipt, "provenance/labels.json")
        package.finish(CARD, "AtomPile Robust Placements", "supervised", dict(PARENT=data.sha256))
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        package.path.rename(out)
    return dict(
        parent=data.sha256,
        sha256=digest(out / "manifest.json"),
        bytes=sum(f.stat().st_size for f in out.rglob("*") if f.is_file()),
        counts=note["counts"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("machines", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    pa.set_cpu_count(1)
    print(json.dumps(build(Snapshot(a.machines, sha256=a.sha256), a.dest), indent=2))


if __name__ == "__main__":
    main()
