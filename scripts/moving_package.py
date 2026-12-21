"""Publishable local diagnostic for displacing one rim hydrogen in a moving gear fragment."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import moving_scores as scores
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from check_release import verify_files

from atompile.fetch import atomic_json, digest
from atompile.release import Package
from nanollm import local_axes

CARD = Path("cards/moving-contacts.md")
TEXT = pa.string()
INT = pa.int32()
REAL = pa.float64()
BOOL = pa.bool_()
VEC = pa.list_(REAL)
XYZ = pa.list_(VEC)
IDS = pa.list_(INT)
LINKS = pa.list_(IDS)
FRAGMENTS = pa.schema(
    dict(
        split=TEXT,
        geometry=INT,
        sha256=TEXT,
        contact=TEXT,
        atomic_numbers=IDS,
        positions_angstrom=XYZ,
        native=INT,
        center=INT,
        parent=INT,
        bushing=INT,
        bond_index=LINKS,
        first_eight=IDS,
        basis=XYZ,
        move_unit=VEC,
    )
)
MOTION = pa.schema(
    dict(
        split=TEXT,
        observation=INT,
        frame=INT,
        geometry=INT,
        study=TEXT,
        design=TEXT,
        pair_sha256=TEXT,
        plan=TEXT,
        stage=TEXT,
        step=INT,
        time_ps=REAL,
        checkpoint_sha256=TEXT,
        contact=TEXT,
        native_index=IDS,
        cut_index=LINKS,
        native_cad_index=IDS,
        machine_forces_ev_a=XYZ,
        machine_projection_ev_a=REAL,
        parent_gap_angstrom=REAL,
        bushing_gap_angstrom=REAL,
        primary=BOOL,
        midpoint=BOOL,
        pbe=BOOL,
    )
)
QUESTIONS = pa.schema(
    dict(
        split=TEXT,
        geometry=INT,
        method=TEXT,
        prompt=TEXT,
        prompt_id=TEXT,
        copies=INT,
        conflicting=BOOL,
        answer=TEXT,
        choice=TEXT,
        stay_ev=REAL,
        away_ev=REAL,
        toward_ev=REAL,
        away_delta_ev=REAL,
        toward_delta_ev=REAL,
        projected_ev_a=REAL,
        finite_difference_ev_a=REAL,
    )
)
LABELS = dict(away="B", stay="A", toward="C")
SPLIT = "diagnostic"


def prompt(x, z, reference, model):
    h, c, b = reference["center"]
    axes = local_axes.isolated(x, h)
    if axes is None:
        raise ValueError("No equivariant frame")
    local = (x - x[h]) @ axes.basis
    coords = np.rint(10000 * local.round(9)).astype(int)
    text = [
        f"Which choice has the lowest total energy for this neutral singlet fragment under {model}?",
        f"Only H {h} may move. Its original parent is C {c}. The bushing carbon is C {b}.",
        "The last 25 hydrogen atoms terminate the boundary. Hold all other positions fixed.",
        "Site, element, x y z in units of 0.0001 Å, relative to the selected H.",
    ]
    text.extend(
        f"{i} {symbol} {a} {y} {v}"
        for i, (symbol, (a, y, v)) in enumerate(
            zip(np.where(z == 6, "C", "H"), coords, strict=True)
        )
    )
    text.extend(
        [
            "A  Keep the hydrogen at the origin.",
            f"B  Move it 0.01 Å directly away from C {b}.",
            f"C  Move it 0.01 Å directly toward C {b}.",
            "Return one letter.",
        ]
    )
    return "\n".join(text), axes


def basis_for_export(x, h, axes):
    """Keep anchor selection and recompute three-component dot products in a fixed order."""
    offsets = np.delete(x - x[h], h, axis=0)
    r = np.array([scores.norm(v) for v in offsets])
    good = np.flatnonzero(r.round(8) <= 5)
    j = local_axes.anchor(offsets, r, good)
    if j is None:
        raise ValueError("Unresolved first anchor")
    a = offsets[j] / r[j]
    y = offsets - np.outer([scores.dot(v, a) for v in offsets], a)
    length = np.array([scores.norm(v) for v in y])
    k = local_axes.anchor(offsets, r, good[length[good] > 0.15 * r[good]])
    if k is None:
        raise ValueError("Unresolved second anchor")
    b = y[k] / length[k]
    basis = np.column_stack([a, b, np.cross(a, b)])
    if not np.allclose(axes.basis, basis, atol=1e-13, rtol=0):
        raise ValueError("Different local basis")
    return basis


def tables(data, x, full, rows, summary):
    mapping = {(r["study"], r["design"]): r for r in data["topology"]}
    fragments = []
    motion = []
    questions = []
    seen = set()
    for rec, row, force in zip(data["records"], rows, full, strict=True):
        i = row["site"]
        j = row["geometry"]
        tp = mapping[row["study"], row["design"]]
        src = tp["mappings"][row["contact"]]
        t = data["reference"][row["contact"]]
        h, c, b = t["center"]
        u = x[j, h] - x[j, b]
        u /= scores.norm(u)
        if (
            not rec["same_eight"]
            or rec["cap_shown"]
            or tp["pair_sha256"] != row["pair_sha256"]
            or rec["id"] != j
            or rec["frame"] != row["frame"]
        ):
            raise ValueError("Incorrect source mapping or neighborhood")
        base = {k: row[k] for k in MOTION.names if k in row}
        motion.append(
            dict(
                **base,
                observation=i,
                native_index=src["source"],
                cut_index=src["caps"],
                native_cad_index=src["reference"],
                machine_forces_ev_a=force.tolist(),
                machine_projection_ev_a=row["gear"],
                parent_gap_angstrom=row["parent"],
                bushing_gap_angstrom=row["gap"],
            )
        )
        if j in seen:
            continue
        if j != len(fragments):
            raise ValueError("Unexpected order of first positions")
        seen.add(j)
        z = np.asarray(t["numbers"])
        axes = local_axes.isolated(x[j], h)
        if axes is None or axes.order.tolist() != rec["fragment_shown"]:
            raise ValueError("Different visible sites")
        fragments.append(
            dict(
                split=SPLIT,
                geometry=j,
                sha256=rec["sha256"],
                contact=row["contact"],
                atomic_numbers=z.tolist(),
                positions_angstrom=x[j].tolist(),
                native=len(src["source"]),
                center=h,
                parent=c,
                bushing=b,
                bond_index=t["edges"],
                first_eight=axes.order.tolist(),
                basis=basis_for_export(x[j], h, axes).tolist(),
                move_unit=u.tolist(),
            )
        )
        for name, v in row["calculations"].items():
            plan = summary["measurements"][name]["plan"]["solver"]
            model = plan["model"]
            if name == "pbe":
                model += "/" + plan["basis"]
            question, _ = prompt(x[j], z, t, model)
            if len(v["energies"]) != 3 or v["choice"] != scores.preference(v["deltas"]):
                raise ValueError("Invalid energy alternatives")
            stay, away, toward = v["energies"]
            questions.append(
                dict(
                    split=SPLIT,
                    geometry=j,
                    method=name,
                    prompt=question,
                    prompt_id=hashlib.sha256(question.encode()).hexdigest(),
                    answer=LABELS[v["choice"]],
                    choice=v["choice"],
                    stay_ev=stay,
                    away_ev=away,
                    toward_ev=toward,
                    away_delta_ev=v["deltas"][1],
                    toward_delta_ev=v["deltas"][2],
                    projected_ev_a=v["force"],
                    finite_difference_ev_a=v["fd"],
                )
            )
    answers = defaultdict(Counter)
    for q in questions:
        answers[q["prompt_id"]][q["answer"]] += 1
    for q in questions:
        labels = answers[q["prompt_id"]]
        q.update(copies=labels.total(), conflicting=len(labels) > 1)
    for name, schema, items in (
        ("fragments", FRAGMENTS, fragments),
        ("motion", MOTION, motion),
        ("questions", QUESTIONS, questions),
    ):
        yield name, pa.Table.from_pylist(items, schema=schema)


def export(data, x, full, rows, summary, pin, packed, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    methods = summary["measurements"]
    if set(methods) != set(scores.METHODS) or any(
        m["plan"]["inputs"] != pin for m in methods.values()
    ):
        raise ValueError("Incomplete method set or inconsistent sources")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        package = Package(work / "out", link_large=False)
        for name, table in tables(data, x, full, rows, summary):
            dest = work / (name + ".parquet")
            pq.write_table(table, dest, compression="zstd", compression_level=6, row_group_size=512)
            package.table(name, SPLIT, dest, rows=len(table))
            if name == "questions":
                answers = Counter(table["answer"].to_pylist())
                conflicting = sum(table["conflicting"].to_pylist())
                repeats = len(table) - len(set(table["prompt"].to_pylist()))
        for name, receipt in methods.items():
            package.table(
                "measurements",
                SPLIT,
                packed / name / "points.parquet",
                key=name + ".parquet",
                rows=receipt["summary"]["points"],
                sha256=receipt["sha256"],
            )
        for name, info in (
            ("study", data["config"]),
            ("fragments", data["reference"]),
            ("input_hashes", data["code"]),
            ("solvers", methods),
            ("summary", summary),
            ("replication", scores.read(scores.REPEAT)),
        ):
            path = work / (name + ".json")
            atomic_json(path, info)
            package.add(path, "provenance/" + name + ".json")
        package.add(
            Path("third_party/Diamond_Machine_Parts.LICENSE"),
            "provenance/Diamond_Machine_Parts.LICENSE",
        )
        manifest = package.finish(
            CARD,
            "AtomPile Moving Contacts",
            "questions",
            dict(PARENT=data["config"]["snapshot"], INPUTS=pin),
        )
        value = digest(package.path / "manifest.json")
        verify_files(package.path, value)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        package.path.rename(out)
    return dict(
        sha256=value,
        bytes=sum(q.stat().st_size for q in out.rglob("*") if q.is_file()),
        counts=manifest["counts"],
        answers=dict(answers),
        repeated_prompts=repeats,
        conflicting_rows=conflicting,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=scores.measure.INPUTS)
    p.add_argument("--packed", type=Path, default=scores.ROOT)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reports", type=Path, required=True)
    a = p.parse_args()
    if any(
        y.resolve().is_relative_to(x.resolve())
        for x in [a.inputs, a.packed]
        for y in [a.out, a.reports]
    ) or a.reports.resolve().is_relative_to(a.out.resolve()):
        p.error("Write outside input folders and keep summaries separate")
    d, x, full, rows, report, traces = scores.analyze(a.inputs, a.packed, a.sha256, True)
    scores.write(a.reports, report, traces)
    result = export(d, x, full, rows, report, a.sha256, a.packed, a.out)
    atomic_json(a.reports / "moving-package.json", result)
    print(result)
