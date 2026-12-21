"""Read and exchange complete prescribed-speed and free-rotor launch records."""

from __future__ import annotations

import json
import math
from dataclasses import asdict

import numpy as np
import pyarrow as pa

from atompile.atlas import referenced
from nanollm import reference
from nanollm.gears.tournament import fingerprint

from . import geometry, study

SPLIT = {"training": "train", "testing": "test", "examples": "diagnostic"}
FLOAT = pa.float64()
INT = pa.int32()
TEXT = pa.string()


def numbers(names):
    return [(k, FLOAT) for k in names.split()]


DESIGN = pa.struct(
    [
        ("mount", pa.struct(numbers("drive output lateral"))),
        *numbers("phase input_tube output_tube"),
    ]
)
COMMON = [
    ("path_id", TEXT),
    ("stage", TEXT),
    ("index", INT),
    ("case", INT),
    ("design", DESIGN),
    (
        "trial",
        pa.struct(
            [
                *numbers("pitch_ps load"),
                ("cold", pa.bool_()),
                ("dt", FLOAT),
                ("pitches", INT),
                ("start", FLOAT),
            ]
        ),
    ),
    ("status", TEXT),
    ("steps", INT),
    *numbers("dt_ps elapsed_ps ratio phase_teeth r_over_sigma bearing_ratio_bound"),
    ("peak_nn", pa.struct(numbers("mesh shaft_a shaft_b guide_a guide_b"))),
    *numbers(
        "peak_input_pn_nm motor_positive_ev net_ev load_ev change_ev residual_ev relative_error delivery"
    ),
    ("violations", pa.list_(TEXT)),
    ("passed", pa.bool_()),
    ("credit", FLOAT),
]
BEARINGS = pa.schema(COMMON)
MOTORS = pa.schema(
    [
        *COMMON,
        ("controller", TEXT),
        ("first_turn", pa.struct([("steps", INT), ("sha256", TEXT)])),
        ("motor", pa.struct(numbers("bias gain limit inertia interval_ps"))),
        ("stride", INT),
        *numbers(
            "input_fraction output_fraction late_input late_output peak_input_speed peak_output_speed"
        ),
        *numbers(
            "fraction_at_limit fraction_zero initial_ke_ev final_ke_ev initial_pe_ev final_pe_ev"
        ),
    ]
)


def path_id(row):
    """Identify a physical integration across split labels and bearing re-registrations."""
    design = row["design"].copy()
    if "motor" not in row:
        # With prescribed input position only the output evolves.
        del design["input_tube"]

    def canonical(x):
        if isinstance(x, dict):
            return {k: canonical(v) for k, v in x.items()}
        if not math.isfinite(x):
            raise ValueError("Nonfinite physical input")
        return 0.0 if x == 0 else float(x)

    return fingerprint(
        canonical(dict(design=design, trial=row["trial"], motor=row.get("motor", {})))
    )


def encode(rows, stage, *, gear=None, transfer=False):
    """The motor study has one shared design. The transfer study logs each design index."""
    if transfer and gear is not None:
        raise ValueError("Choose one motor protocol")
    motor = gear is not None or transfer
    schema = MOTORS if motor else BEARINGS
    output = []
    for row in rows:
        data = dict(row)
        if transfer:
            if data["stage"] != stage or type(data.get("index")) is not int:
                raise ValueError("Expected an indexed torque launch")
        elif motor:
            if data["stage"] != stage or "index" in data:
                raise ValueError("Unexpected torque run")
            data["index"] = gear
        else:
            if "stage" in data:
                raise ValueError("Unexpected speed run")
            data["stage"] = stage
        data.update(path_id=path_id(row), passed=not row["violations"])
        output.append(data)
    table = pa.Table.from_pylist(output, schema=schema)
    if not output or table.to_pylist() != output:
        raise ValueError("Changed or unrepresented launch field")
    return table


def decode(table, stage, *, gear=None, transfer=False):
    if transfer and gear is not None:
        raise ValueError("Choose one motor protocol")
    if not table.schema.equals(MOTORS if gear is not None or transfer else BEARINGS):
        raise ValueError("Wrong launch schema")
    rows = table.to_pylist()
    for row in rows:
        if (
            row.pop("path_id") != path_id(row)
            or row.pop("passed") != (not row["violations"])
            or row["stage"] != stage
        ):
            raise ValueError("Different path, verdict or stage")
        if gear is not None:
            if row.pop("index") != gear:
                raise ValueError("Changed motor gear")
        elif not transfer:
            del row["stage"]
    return rows


def restore(row, **inputs):
    """Recover exact integer and float representations for checking the simulation hash."""
    for k, value in inputs.items():
        expected = asdict(value)
        if row[k] != expected:
            raise ValueError("Different scheduled input")
        row[k] = expected


def pieces():
    body = geometry.assembly()
    row = reference.parse_mmp(geometry.raw(), geometry.PATH)
    anchors, driven = row["set_indices"]
    index = np.arange(len(body.xyz), dtype=np.int32)
    sites = pa.table(
        dict(
            site=index,
            number=body.numbers,
            component=np.take(["tube_b", "tube_a", "gear_a", "gear_b"], body.chunks).tolist(),
            anchor=np.isin(index, anchors),
            moveme=np.isin(index, driven),
            x_angstrom=body.xyz[:, 0],
            y_angstrom=body.xyz[:, 1],
            z_angstrom=body.xyz[:, 2],
        )
    )
    edges = pa.table(
        dict(i=body.bonds[:, 0], j=body.bonds[:, 1], code=np.array(row["bond_code"], np.int8))
    )
    return sites, edges


def designs(cfg):
    nominal = [0] * 7
    rows = [
        dict(index=i, design=asdict(study.candidate(cfg, spec, nominal)))
        for i, spec in enumerate(study.designs(cfg))
    ]
    return pa.Table.from_pylist(rows, schema=pa.schema([("index", INT), ("design", DESIGN)]))


class Drawing:
    """Recover the launch coordinates using only the dataset and a rigid rotation."""

    def __init__(self, db):
        path = referenced(db.root, db.files, "provenance/bevel-checks.json")
        report = json.loads(path.read_bytes())
        if report["provenance"]["assembly"] != geometry.RAW:
            raise ValueError("Unexpected right-angle drawing")
        cfg = report["geometry"]
        self.axes = np.array([cfg[k]["axis"] for k in ("drive", "output")])
        self.centers = np.array([cfg[k]["center"] for k in ("drive", "output")])
        sites = pa.Table.from_batches(list(db.batches("sites", "train", batch_size=16384)))
        self.numbers = sites["number"].to_numpy()
        self.xyz = np.stack([sites[k + "_angstrom"].to_numpy() for k in "xyz"], axis=1)
        self.component = np.array(sites["component"].to_pylist())
        if (
            len(sites) != 10092
            or not np.array_equal(sites["site"].to_numpy(), np.arange(len(sites)))
            or not np.isin(self.numbers, [1, 6]).all()
            or not np.isfinite(self.xyz).all()
            or not np.isin(self.component, ["gear_a", "gear_b", "tube_a", "tube_b"]).all()
            or self.axes.shape != (2, 3)
            or self.centers.shape != (2, 3)
            or not np.all(np.isfinite(self.centers))
            or not np.allclose(np.linalg.norm(self.axes, axis=1), [1, 1], atol=1e-12, rtol=0)
            or abs(self.axes[0] @ self.axes[1]) > 0.01
        ):
            raise ValueError("Invalid site or shaft record")

    def launch(self, row):
        d = row["design"]
        m = d["mount"]
        a, b = self.axes
        cross = np.cross(a, b)
        offset = (m["drive"] * a, -m["output"] * b + m["lateral"] * cross / np.linalg.norm(cross))
        start = row["trial"]["start"]
        angles = ((start / 8, d["input_tube"]), ((start + d["phase"]) / 8, d["output_tube"]))
        xyz = np.empty_like(self.xyz)
        for i, suffix in enumerate(("_a", "_b")):
            center, axis = self.centers[i], self.axes[i]
            for body, turns in zip(("gear", "tube"), angles[i], strict=True):
                ids = self.component == body + suffix
                v = self.xyz[ids] - center
                t = 2 * np.pi * turns
                # Rodrigues' formula, with all rows in the original atom order.
                rotated = v * np.cos(t) + np.cross(axis, v) * np.sin(t)
                rotated += np.outer(v @ axis, axis) * (1 - np.cos(t))
                xyz[ids] = center + rotated + offset[i]
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid launch position")
        return xyz
