"""Use single-point GFN2-xTB energy differences to score proposed atom displacements."""

from __future__ import annotations

import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm import local_axes as axes

from . import contact
from .fetch import digest

SCHEMA = pa.schema(
    dict(
        split=contact.TEXT,
        fragment=contact.TEXT,
        input_sha256=contact.TEXT,
        result_sha256=contact.TEXT,
        center=contact.INT,
        source_site=contact.INT,
        frame=contact.TEXT,
        step_angstrom=contact.REAL,
        answer=contact.TEXT,
        direction=contact.VEC,
        method=contact.TEXT,
        origin_ev=contact.REAL,
        change_ev=contact.REAL,
    ),
    metadata={b"atompile": b"contact-steps-v1"},
)
TABLE = "contact_steps"


def menus(geometry, path):
    data = contact.load(path)
    recipe = data["recipe"]
    name = geometry["fragment"]
    cfg = json.loads(geometry["settings"])
    numbers = geometry["atom_numbers"]
    xyz = np.asarray(geometry["positions_angstrom"])
    files = [Path("scripts") / f for f in ("step_energies.py", "cluster_energy.py")]
    files.append(Path(axes.__file__))
    if (
        geometry["method"] != "xtb"
        or len(numbers) != 57
        or len(geometry["source_ids"]) != 32
        or recipe["input"] != geometry["input_sha256"]
        or name != recipe["fragment"]
        or recipe["method"] != cfg
        or cfg["model"] != "GFN2-xTB"
        or recipe["code"] != {f.name: digest(f) for f in files}
        or recipe["steps"] != list(axes.STEPS)
        or not abs(data["origin_ev"] - geometry["energy_ev"]) <= 1e-7
    ):
        raise ValueError("Inconsistent single-point energy panel")
    sha = digest(path)
    out, errors = [], {s: [] for s in axes.STEPS}
    expected = itertools.product(range(32), ("file", "local"), axes.STEPS)
    for row, (i, frame, step) in zip(data["choices"], expected, strict=True):
        lab = frame == "file"
        directions = axes.SIGNED if lab else axes.isolated(xyz, i).moves
        changes = np.asarray(row["change_ev"])
        if (
            (row["center"], row["frame"], row["step_angstrom"]) != (i, frame, step)
            or row["source_site"] != geometry["source_ids"][i]
            or not np.allclose(directions, row["directions"], rtol=0, atol=1e-10)
            or changes.shape != (6,)
            or not np.isfinite(changes).all()
        ):
            raise ValueError("Mismatched atom, distance, axis or energy")
        force_fd = (changes[1::2] - changes[::2]) / (2 * step)
        target = directions[::2] @ geometry["force_ev_a"][i]
        err = float(np.max(np.abs(target - force_fd)))
        if not err <= 0.002 * (step / 0.005) ** 2:
            raise ValueError("Energy changes disagree with the analytic gradient")
        errors[step].append(err)
        for action, v, change in zip(axes.ACTIONS, directions, changes, strict=True):
            out.append(
                dict(
                    split=contact.SPLIT,
                    fragment=name,
                    method=cfg["model"],
                    input_sha256=geometry["input_sha256"],
                    result_sha256=sha,
                    center=i,
                    source_site=row["source_site"],
                    frame=frame,
                    step_angstrom=step,
                    answer=action,
                    direction=v.tolist(),
                    origin_ev=data["origin_ev"],
                    change_ev=float(change),
                )
            )
    return out, {s: max(errors[s]) for s in errors}


def run(geometries, folder):
    keys = {k for k in contact.keyset() if "-2-" in k}
    if set(geometries) != keys:
        raise ValueError("Expected four matched 57-atom panels")
    rows, checks = [], {}
    for name, g in sorted(geometries.items()):
        items, checks[name] = menus(g, folder / (name + ".json"))
        rows.extend(items)
    return rows, dict(
        method="GFN2-xTB",
        measurements=len(rows),
        sites=128,
        frame_choices=[*axes.NAMES],
        steps_angstrom=list(axes.STEPS),
        max_abs_error_ev_a={str(s): max(v[s] for v in checks.values()) for s in axes.STEPS},
    )


def add_release(package, contacts, folder):
    contact.validate(contacts)
    frames = pq.ParquetFile(contacts / "interface_forces.parquet").read().to_pylist()
    cases = {r["fragment"]: r for r in frames if r["shell"] == 2 and r["method"] == "xtb"}
    rows, _ = run(cases, folder)
    for name, sha in check_questions(folder, frames).items():
        package.table(name, contact.SPLIT, folder / (name + ".parquet"), rows=128, sha256=sha)
    package.add(folder / "questions.json", "provenance/steps/questions.json")
    for name in sorted(cases):
        package.add(folder / (name + ".json"), "provenance/steps/" + name + ".json")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / (TABLE + ".parquet")
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path, compression="zstd")
        package.table(TABLE, contact.SPLIT, path, rows=len(rows))


def fragment_examples(frames):
    """Paired questions for the native sites, without a force size or dominance screen."""
    from nanollm import contact_probe, sites

    from . import direction, tasks

    lab, local = [], []
    for geometry in sorted(frames, key=lambda r: r["fragment"]):
        if geometry["method"] != contact.PBE or geometry["shell"] != 2:
            continue
        frame = dict(
            atomic_numbers=geometry["atom_numbers"],
            positions_angstrom=geometry["positions_angstrom"],
            forces_ev_a=geometry["force_ev_a"],
            pbc=[False] * 3,
            method=contact_probe.METHOD,
        )
        for probe in contact_probe.questions(geometry):
            if probe.query.task != "force":
                continue
            i = probe.query.center
            parent = tasks.Example(
                "test",
                tasks.composition(frame["atomic_numbers"]),
                "force",
                geometry["fragment"],
                geometry["input_sha256"],
                (i,),
                probe.query.render(),
                axes.ACTIONS,
                axes.ACTIONS[sites.signed_label(probe.direction)],
                json.dumps(dict(center=i, target_force_ev_a=probe.direction), allow_nan=False),
            )
            question = direction.render(parent, frame)
            if question is None:
                raise ValueError("Ambiguous contact frame")
            lab.append(parent)
            local.append(question)
    if len(lab) != 128 or len({ex.id for ex in lab + local}) != 256:
        raise ValueError("Expected distinct local and Cartesian questions on all 128 native sites")
    return dict(contacts_local=local, contacts_file=lab)


def check_questions(folder, frames=None):
    from . import curriculum

    data = contact.load(folder / "questions.json")
    if set(data) != {"contacts_local", "contacts_file"}:
        raise ValueError("Expected both frame conventions")
    targets = fragment_examples(frames) if frames is not None else None
    for name, sha in data.items():
        file = folder / (name + ".parquet")
        if digest(file) != sha:
            raise ValueError("Changed diagnostic questions")
        if targets:
            from . import direction

            for ex, target in zip(curriculum.examples([file]), targets[name], strict=True):
                if name == "contacts_local":
                    direction.match(ex, target)
                elif ex != target:
                    raise ValueError("Cartesian probe changed")
    return data
