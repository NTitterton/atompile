"""Cross-check passive support results against the same fixed-rate installations."""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears.tournament import fingerprint
from nanollm.transmission import radial
from nanollm.transmission import radial_panel as panel

from . import torque
from .fetch import atomic_json, digest
from .torque import FLAG, INT, REAL, TEXT

ROOT = Path("artifacts/atompile/radial")
REPORT = Path("reports/radial.json")
ENERGIES = ("contact_ev", "rotation_ev", "translation_ev", "spring_ev")
FIELDS = (
    "elapsed_ps",
    "initial_phase_teeth",
    "ratio_fraction",
    "delivery_fraction",
    "min_r_over_sigma",
    "peak_phase_teeth",
    "peak_driver_nn",
    "peak_follower_nn",
    "peak_reaction_nn",
    "min_travel_angstrom",
    "max_travel_angstrom",
    "rms_travel_angstrom",
    "net_work_ev",
    "positive_work_ev",
    "load_work_ev",
    "mount_heat_ev",
    "delta_energy_ev",
    "energy_error_ev",
    "energy_error_fraction",
)
SETTINGS = (
    "span_angstrom",
    "axial_angstrom",
    "stroke_angstrom",
    "dt_ps",
    "stiffness_n_m",
    "damping_ratio",
    "spring_ev_a2",
    "damping_ev_ps_a2",
    "mass_ev_ps2_a2",
    "inertia_ev_ps2",
    "centroid_offset_angstrom",
)
TABLE = pa.schema(
    dict(
        split=TEXT,
        design=TEXT,
        case=INT,
        group=INT,
        resolution=TEXT,
        support=TEXT,
        clock=INT,
        load_pn_nm=REAL,
        pitch_ps=REAL,
        support_nn=REAL,
        pitches=INT,
        driver_start=INT,
        scale=REAL,
        **dict.fromkeys(SETTINGS, REAL),
        steps=INT,
        status=TEXT,
        reason=TEXT,
        **dict.fromkeys(FIELDS, REAL),
        **{"delta_" + k: REAL for k in ENERGIES},
        accurate=FLAG,
        admissible=FLAG,
        credit=REAL,
        failures=pa.list_(TEXT),
        motor_block_sha256=TEXT,
    )
)


def check(y):
    """Reconstruct the score including the support loss and the change in stored energy."""
    if y["status"] not in {"unseated", "slipped", "collision", "travel", "completed"}:
        raise ValueError("Unknown termination")
    if y["status"] == "unseated":
        if (
            not y["reason"]
            or y["steps"]
            or y["admissible"]
            or y["credit"]
            or y["accurate"]
            or y["failures"] != ["unseated"]
            or any(y[k] is not None for k in FIELDS)
        ):
            raise ValueError("Invalid engagement failure")
        return
    if not all(math.isfinite(y[k]) for k in FIELDS if k != "delivery_fraction"):
        raise ValueError("Nonfinite result")
    done = y["status"] == "completed"
    torque.close(y["elapsed_ps"], y["steps"] * y["dt_ps"])
    if done:
        torque.close(y["elapsed_ps"], y["pitch_ps"] * y["pitches"])
    low, high = y["min_travel_angstrom"], y["max_travel_angstrom"]
    excursion = max(abs(low), abs(high))
    if (
        not low <= 0 <= high
        or not 0 <= y["rms_travel_angstrom"] <= excursion + 1e-10
        or done
        and excursion > y["stroke_angstrom"]
        or y["status"] == "travel"
        and excursion <= y["stroke_angstrom"]
        or y["status"] == "collision"
        and y["min_r_over_sigma"] >= 0.62
        or y["status"] == "slipped"
        and y["peak_phase_teeth"] <= 0.45
    ):
        raise ValueError("Bad motion or travel limit")
    loss = y["mount_heat_ev"]
    useful = y["load_work_ev"]
    positive = y["positive_work_ev"]
    delta = sum(y["delta_" + k] for k in ENERGIES)
    if (
        min(loss, useful, positive, y["delta_spring_ev"], y["delta_translation_ev"]) < 0
        or y["delta_spring_ev"] > 0.5 * y["spring_ev_a2"] * excursion**2 + 1e-10
        or y["support"] == "check"
        and (loss > 0 or excursion > 0)
    ):
        raise ValueError("Impossible stored energy or heat")
    torque.close(y["delta_energy_ev"], delta)
    residual = y["net_work_ev"] - useful - loss - delta
    error = abs(residual) / max(positive, useful + loss, abs(delta), 1e-8)
    torque.close(y["energy_error_ev"], residual)
    torque.close(y["energy_error_fraction"], error)
    supply = positive + max(0, -delta)
    fraction = useful / supply if done and supply > 1e-10 else None
    if fraction is None:
        if y["delivery_fraction"] is not None:
            raise ValueError("Invented work fraction")
    else:
        torque.close(y["delivery_fraction"], fraction)
    torque.close(y["peak_reaction_nn"], max(y["peak_driver_nn"], y["peak_follower_nn"]))
    accurate = fraction is not None and error <= 0.005 and 0 <= fraction <= 1 + 2 * error + 1e-8
    failed = []
    if not done:
        failed.append(y["status"])
    elif not accurate:
        failed.append("accounting")
    for label, miss in (
        ("tracking", abs(y["ratio_fraction"] - 1) > 0.05),
        ("clearance", y["min_r_over_sigma"] < 0.68),
        ("phase", y["peak_phase_teeth"] > 0.30),
        ("driver", y["peak_driver_nn"] > y["support_nn"]),
        ("follower", y["peak_follower_nn"] > y["support_nn"]),
    ):
        if miss:
            failed.append(label)
    if failed != y["failures"] or y["admissible"] != bool(not failed) or y["accurate"] != accurate:
        raise ValueError("Changed support verdict")
    torque.close(y["credit"], 0.0 if failed else min(1.0, fraction))


def slot(row):
    return row["design"], row["case"], row["resolution"]


def controls(folder):
    file = folder / "motor_response.parquet"
    info = panel.read(folder / "manifest.json")
    if info["sha256"] != digest(file):
        raise ValueError("Wrong motor data")
    observed = pq.ParquetFile(file).read().to_pylist()
    inputs = {}
    for row in observed:
        if row["condition"] == "prescribed":
            torque.verify(row)
            inputs[slot(row)] = row
    if len(inputs) != 960:
        raise ValueError("Wrong fixed-rate panel")
    return info["identity"], inputs


SHARED = (
    "design",
    "case",
    "group",
    "resolution",
    "clock",
    "load_pn_nm",
    "pitch_ps",
    "support_nn",
    "pitches",
    "driver_start",
    "scale",
)


def extract(key, label, t, ref):
    req = t["request"]
    if (
        req["loads"] != [ref["load_pn_nm"]]
        or req["pitch_ps"] != ref["pitch_ps"]
        or req["start"] != ref["driver_start"]
        or req["span_delta"] != ref["span_delta"]
        or req["axial_delta"] != ref["axial_delta"]
        or req["scale"] != ref["scale"]
        or req["support_nn"] != ref["support_nn"]
        or t["pitches"] != ref["pitches"]
        or t["clock"] != ref["clock"]
        or t["cold"]
        or key != slot(ref)
    ):
        raise ValueError("Different radial and fixed installation")
    return dict(
        split="diagnostic",
        support=label,
        motor_block_sha256=ref["block_sha256"],
        **{k: ref[k] for k in SHARED},
        **{
            k: t[k]
            for k in (*SETTINGS, "steps", "status", "accurate", "admissible", "credit", "failures")
        },
        **{k: t.get(k) for k in (*FIELDS, "reason")},
        **{"delta_" + k: t.get("stored", {}).get(k) for k in ENERGIES},
    )


def compare(rows, proof, prior, refs):
    """Pair all moving and fixed controls at exactly the same installation and resolution."""
    cfg = proof["settings"]
    if fingerprint(prior) != proof["source"]:
        raise ValueError("The fixed controls changed")
    expected = {
        (name, c["case"], res, k): v
        for name, c, res, arms in panel.scheduled(proof, prior)
        for k, v in arms.items()
    }
    output = {key: {"fixed": panel.fixed(r, r["support_nn"])} for key, r in refs.items()}
    errors = []
    for row in rows:
        key = slot(row)
        label = row["support"]
        if (*key, label) not in expected:
            raise ValueError("Repeated or unknown support")
        k = expected.pop((*key, label))
        ref = refs[key]
        if (
            row["split"] != "diagnostic"
            or row["motor_block_sha256"] != ref["block_sha256"]
            or any(row[j] != ref[j] for j in SHARED)
            or row["initial_phase_teeth"] != ref["initial_phase_teeth"]
            or row["reason"] != ref["reason"]
            or row["stiffness_n_m"] != k
            or row["damping_ratio"] != (cfg["zeta"] if k else None)
            or row["stroke_angstrom"] != cfg["stroke_angstrom"]
            or not min(row["mass_ev_ps2_a2"], row["inertia_ev_ps2"]) > 0
        ):
            raise ValueError("Mismatched support controls")
        for j in ("span_angstrom", "axial_angstrom", "dt_ps"):
            torque.close(row[j], ref[j])
        spring = (k or 0.0) / radial.TO_NEWTON_PER_METER
        torque.close(row["spring_ev_a2"], spring)
        torque.close(
            row["damping_ev_ps_a2"], 2 * cfg["zeta"] * math.sqrt(spring * row["mass_ev_ps2_a2"])
        )
        check(row)
        if label == "check":
            errors.append(panel.check_control(output[key]["fixed"], row))
        else:
            output[key][label] = row
    if expected or len(errors) != 96:
        raise ValueError("Partial radial panel")
    return output, max(errors)


def stats(group):
    ok = [y for y in group if y["admissible"]]
    accurate = [y for y in group if y["accurate"]]

    def mean(key, values):
        return float(np.mean([x[key] for x in values])) if values else None

    return dict(
        trials=len(group),
        passes=len(ok),
        accurate=len(accurate),
        state=dict(Counter(y["status"] for y in group)),
        credit=mean("credit", group),
        delivery_pass=mean("delivery_fraction", ok),
        peak_pass_nn=mean("peak_reaction_nn", ok),
        mount_heat_accurate_ev=mean("mount_heat_ev", accurate),
        load_work_accurate_ev=mean("load_work_ev", accurate),
        travel_accurate_angstrom=mean("rms_travel_angstrom", accurate),
    )


def summarize(rows, proof, prior, refs):
    table, err = compare(rows, proof, prior, refs)
    cfg = proof["settings"]
    draws = torque.draws(dict(plan=cfg, cases=prior["cases"]))
    ci = cfg["bootstrap"]["interval"]
    policies = list(prior["designs"])
    choices = ["fixed", *map(str, cfg["stiffness_n_m"])]

    def samples(name, label, refined=False):
        return [
            table[name, i, "refine" if refined else "regular"][label]
            for i in range(96)
            if not refined or (name, i, "refine") in table
        ]

    def field(name, label, key):
        return np.asarray([v[key] for v in samples(name, label)], dtype=float)

    methods = {}
    for name in policies:
        methods[name] = {}
        for label in choices:
            main = samples(name, label)
            small = samples(name, label, True)
            repeat = [
                (table[name, i, "regular"][label], table[name, i, "refine"][label])
                for i in range(96)
                if (name, i, "refine") in table
            ]
            shifts = (
                {
                    k: torque.contrast(field(name, label, k), field(name, "fixed", k), draws, ci)
                    for k in ("admissible", "credit")
                }
                if label != "fixed"
                else {}
            )
            methods[name][label] = dict(
                **stats(main),
                change_vs_fixed=shifts,
                refined=stats(small),
                decisions_changed=sum(a["admissible"] != b["admissible"] for a, b in repeat),
            )
    comparisons = {}
    for a, b in prior["plan"]["contrasts"]:
        contrasts = {}
        for label in choices:
            common = [
                (u, v)
                for u, v in zip(samples(a, label), samples(b, label), strict=True)
                if u["admissible"] and v["admissible"]
            ]

            def value(k, arm=label, a=a, b=b):
                return torque.contrast(field(a, arm, k), field(b, arm, k), draws, ci)

            effect = field(a, label, "credit") - field(b, label, "credit")
            other = field(a, "fixed", "credit") - field(b, "fixed", "credit")
            contrasts[label] = dict(
                credit=value("credit"),
                passes=value("admissible"),
                change_in_contrast=torque.contrast(effect, other, draws, ci),
                common_pass=len(common),
                delivery_common=[
                    float(np.mean([v[j]["delivery_fraction"] for v in common])) for j in (0, 1)
                ]
                if common
                else None,
            )
        comparisons[a + "-" + b] = contrasts
    return dict(
        settings=cfg,
        sha256=fingerprint(proof),
        fixed_study=proof["source"],
        systems=prior["designs"],
        trials=len(rows),
        original_controls=len(refs),
        additional_fixed_checks=96,
        largest_relative_error=err,
        steps=sum(r["steps"] for r in rows),
        max_centroid_offset_angstrom=max(r["centroid_offset_angstrom"] for r in rows),
        methods=methods,
        comparisons=comparisons,
    )


def validate(folder, motor):
    meta = panel.read(folder / "manifest.json")
    file = folder / "radial_support.parquet"
    prior, refs = controls(motor)
    if meta["sha256"] != digest(file) or meta["motor"] != digest(motor / "manifest.json"):
        raise ValueError("Changed radial measurements or motor panel")
    table = pq.ParquetFile(file)
    if table.schema_arrow != TABLE or table.metadata.num_rows != 2976:
        raise ValueError("Wrong passive axle table")
    report = summarize(table.read().to_pylist(), meta["proof"], prior, refs)
    if report != meta["report"]:
        raise ValueError("Changed radial comparison")
    return meta


def build(folder=ROOT, root=panel.ROOT, motor=torque.ROOT):
    if folder.exists():
        raise FileExistsError(folder)
    proof, prior, designs = panel.setup()
    table, stamp = panel.collect(root, proof, prior, designs)
    original, refs = controls(motor)
    if original != prior:
        raise ValueError(
            "The old motor report and radial simulator require the same source settings"
        )
    rows = [
        extract(key, label, obs, refs[key])
        for key, results in table.items()
        for label, obs in results.items()
        if label != "fixed"
    ]
    report = summarize(rows, proof, prior, refs)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        file = data / "radial_support.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=TABLE), file, compression="zstd")
        atomic_json(
            data / "manifest.json",
            dict(
                proof=proof,
                blocks=stamp,
                sha256=digest(file),
                motor=digest(motor / "manifest.json"),
                report=report,
            ),
        )
        validate(data, motor)
        data.rename(folder)
    return report


def add_release(package, folder, motor):
    meta = validate(folder, motor)
    package.table(
        "radial_support",
        "diagnostic",
        folder / "radial_support.parquet",
        rows=meta["report"]["trials"],
        sha256=meta["sha256"],
    )
    package.add(folder / "manifest.json", "provenance/radial.json")
