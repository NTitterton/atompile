"""Bundle frozen player observations separately from all long-run labels."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import league_learn as learner
import league_moves as moves
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from atompile import integrity
from atompile.atlas import referenced
from atompile.curriculum import examples
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.gears.cycle_inputs import ROWS, SCHEMA, TABLE, Inputs
from nanollm.gears.screen import COLUMNS

CARD = Path("cards/cycle-inputs.md")
ARCHIVE = Path("artifacts/experiments/cycle-inputs")
CERT = "cycle-inputs.json"
SPLITS = {"train": "play", "test": "test"}


def inputs(a, split, snapshot):
    role = SPLITS[split]
    spec, weights, obs, receipt, records, features = learner.collect(a, role)
    key = f"data/design/{role}/drive.parquet"
    path = referenced(snapshot.root, snapshot.files, key)
    dataset = learner.states.features(snapshot, "drive", role)
    if [(x.id, x.prompt) for x in examples([path])] != [(x.id, x.prompt) for x in dataset.rows]:
        raise ValueError("Different question source")
    menus, indices = learner.views(records, features, dataset)
    frozen = obs.hidden.numpy()
    states = frozen.astype(np.float32)
    meshes = tuple(r["brief"].mesh for r in records.values())
    data = Inputs(tuple(menus), meshes, states)
    if (
        len(menus) != ROWS[split]
        or not np.array_equal(frozen, states)
        or [q.id for q in menus] != list(records)
        or snapshot.sha256 != receipt["states"]["recipe"]["source"]
    ):
        raise ValueError("Changed state or request order")
    proof = dict(
        sha256=data.sha256,
        input=receipt,
        meshes=dict(Counter(meshes)),
        indices=indices if split == "test" else "all",
    )
    return data, proof, weights, spec


def prepare(a, snapshot):
    sets = {}
    proofs = {}
    for split in SPLITS:
        data, proof, weights, spec = inputs(a, split, snapshot)
        sets[split] = data
        proofs[split] = proof
    left, right = sets.values()
    if set(left.meshes) & set(right.meshes) or {q.id for q in left.requests} & {
        q.id for q in right.requests
    }:
        raise ValueError("Training and test requests must be disjoint")
    info = dict(
        parent=snapshot.sha256,
        splits=proofs,
        encoder=learner.states.NAME,
        revision=learner.states.metadata("gpt-oss")["revision"],
        proposals=learner.panel.read(a.reports / moves.SEAL)["plan"]["weights"],
    )
    content = dict(
        observations=info,
        columns=list(COLUMNS),
        linear=weights,
        recipe=spec,
        proposals=learner.panel.read(a.reports / moves.SEAL),
    )
    return sets, content


def verify(folder, sets, content, pin):
    source = Snapshot(folder, sha256=pin)
    actual = integrity.verify(source.root, sha256=pin)
    for name, value in content.items():
        path = referenced(source.root, source.files, "provenance/" + name + ".json")
        if learner.panel.read(path) != value:
            raise ValueError("Changed input provenance")
    for split, data in sets.items():
        Inputs.read(source, split).check_against(data)
    return {**actual, **content["observations"]}


def publish(dest, machines, sets, content):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp)
        release = Package(scratch / "package", link_large=False)
        for split, observations in sets.items():
            path = scratch / (split + ".parquet")
            table = observations.to_table()
            if not table.schema.equals(SCHEMA):
                raise ValueError("Incorrect observations")
            pq.write_table(
                table,
                path,
                row_group_size=128,
                compression="zstd",
                compression_level=6,
                use_dictionary=["mesh"],
                use_byte_stream_split=["hidden.list.element"],
            )
            if not table.equals(pq.read_table(path, use_threads=False)):
                raise ValueError("Failed Parquet round trip")
            release.table(TABLE, split, path, rows=ROWS[split])
        for name in ("catalog.json", "objects.csv", "Diamond_Machine_Parts.LICENSE"):
            key = "provenance/" + name
            release.add(
                referenced(machines.root, machines.files, key),
                key,
                sha256=machines.files[key]["sha256"],
            )
        for name, value in content.items():
            path = scratch / (name + ".json")
            atomic_json(path, value)
            release.add(path, "provenance/" + path.name)
        release.finish(
            CARD,
            "AtomPile Cycle Inputs",
            TABLE,
            dict(
                MACHINES=machines.sha256,
                REVISION=content["observations"]["revision"],
                TRAIN=sets["train"].sha256,
                TEST=sets["test"].sha256,
            ),
        )
        ref = verify(release.path, sets, content, digest(release.path / "manifest.json"))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        release.path.rename(dest)
    return ref


def main(a):
    spec, motion = moves.settings()
    machines = Snapshot(a.machines, sha256=motion["machines"])
    if spec["machines"] != machines.sha256:
        raise ValueError("Different provenance")
    sets, content = prepare(a, machines)
    path = a.receipt or a.reports / CERT
    if a.verify:
        expected = learner.panel.read(path)
        certificate = verify(a.out, sets, content, expected["sha256"])
        if expected != certificate:
            raise ValueError("Wrong state certificate")
    else:
        certificate = publish(a.out, machines, sets, content)
        learner.panel.source.write_once(path, certificate)
    print(certificate["sha256"], certificate["bytes"], "bytes", certificate["files"], "files")
    for split, group in sets.items():
        print(split, len(group.requests), group.sha256)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, default=learner.states.STATES)
    p.add_argument("--boundaries", type=Path, default=learner.states.CACHE)
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=ARCHIVE)
    p.add_argument("--receipt", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if any(
        a.out.resolve().is_relative_to(d.resolve())
        for d in (a.states, a.boundaries, a.machines, a.reports)
    ):
        p.error("Keep snapshots separate")
    pa.set_cpu_count(1)
    torch.set_num_threads(1)
    main(a)
