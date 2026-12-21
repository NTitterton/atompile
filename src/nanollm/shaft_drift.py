"""A fresh two-by-two sleeve comparison motivated by a single observed policy change."""

from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import dynamics, geometry, lammps
from . import spin_transfer as spin
from .synthesis.outcomes import paired, resample

ARMS = ("supervised", "register_only", "length_only", "self_play")
CONFIG = Path("configs/shaft-drift.json")
SHA = "14e03de12dda1507fbec34ef1c570c7ecdabf4ccdfa4e3f06a52332f44f79b25"
PARENT = Path("reports/spin-transfer.json")


def prepare(config=CONFIG, parent=PARENT):
    if digest(config) != SHA:
        raise ValueError("Changed drift test")
    cfg = spin.read(config)
    if digest(parent) != cfg["parent_sha256"]:
        raise ValueError("Changed earlier sleeve selection")
    original = spin.read(parent)
    basis = original["settings"]
    shaft = cfg["shaft"]
    labels = [
        geometry.Bearing.parse(f"{shaft}_{cfg['sleeve']}x{k}_{z}").key
        for k in cfg["bands"]
        for z in cfg["register_angstrom"]
    ]
    choices = dict(zip(ARMS, (dict(design=x) for x in labels), strict=True))
    if (
        len(set(labels)) != 4
        or any(
            choices[key]["design"] != original["shafts"][shaft][key]["design"]
            for key in ("supervised", "self_play")
        )
        or set(cfg["seeds"]) & set(basis["seeds"])
        or len(set(cfg["seeds"])) != 8
        or cfg["steps"] != basis["steps"] * 4
        or any(
            cfg[k] != basis[k]
            for k in (
                "load_nn",
                "dt_ps",
                "sample_every",
                "omega_rad_ps",
                "temperature_k",
                "warmup_steps",
            )
        )
        or (cfg["omega_rad_ps"], cfg["dt_ps"], cfg["sample_every"], cfg["load_nn"])
        != (dynamics.OMEGA, dynamics.DT_PS, dynamics.STRIDE, dynamics.LOAD_NN)
    ):
        raise ValueError("Inconsistent crossover with bearing study")
    return dict(
        settings=cfg,
        protocol_sha256=SHA,
        requests=[dict(id=cfg["version"], request=dict(shaft=shaft), selected=choices)],
        source={m.__name__: digest(Path(m.__file__)) for m in (lammps, geometry, dynamics, spin)},
        potential=lammps.POTENTIAL_SHA256,
    )


def contrasts(values, draws):
    """Rows in ARMS order. Positive differences indicate larger values."""
    a, b, c, d = np.asarray(values, dtype=float)
    return {
        "self_play_minus_supervised": paired(d, a, draws),
        "length": paired((c + d) / 2, (a + b) / 2, draws),
        "register": paired((b + d) / 2, (a + c) / 2, draws),
        "register_at_eight_minus_register_at_five": paired(d - c, b - a, draws),
    }


def displacement(trace, bearing):
    z = np.array(trace["shaft_center_angstrom"])[:, 2]
    time_ps = np.asarray(trace["time_ps"])
    prefix = z[time_ps <= 16.0]
    return dict(
        release_z_angstrom=float(z[0]),
        shift_before_release_angstrom=float(z[0] - bearing.register),
        first_16ps_peak_angstrom=float(abs(prefix - z[0]).max()),
        peak_absolute_z_angstrom=float(abs(z).max()),
        final_z_angstrom=float(z[-1]),
    )


def summarize(plan, results):
    if (
        results.keys() != spin.cases(plan).keys()
        or len({v["binary"] for v in results.values()}) != 1
        or len({v["plan"] for v in results.values()}) != 1
    ):
        raise ValueError("Incomplete drift panel or mixed inputs")
    cfg = plan["settings"]
    draws = resample([0] * len(cfg["seeds"]), draws=cfg["draws"], label=cfg["version"])
    choices = plan["requests"][0]["selected"]
    runs = []
    for key in ARMS:
        label = choices[key]["design"]
        b = geometry.Bearing.parse(label)
        for seed in cfg["seeds"]:
            row = results[label, seed]
            runs.append(
                dict(
                    arm=key,
                    bearing=label,
                    seed=seed,
                    sha256=row["sha256"],
                    input_sha256=row["input_sha256"],
                    **row["metrics"],
                    **displacement(row["trace"], b),
                )
            )
    first = next(iter(results.values()))
    metrics = [k for k in runs[0] if k.endswith("_angstrom") or k in spin.MEASURES]
    groups = {key: [r for r in runs if r["arm"] == key] for key in ARMS}
    effects = {
        m: contrasts([[r[m] for r in rows] for rows in groups.values()], draws) for m in metrics
    }
    return dict(
        settings=cfg,
        plan=first["plan"],
        binary=first["binary"],
        trials=len(runs),
        primary=effects["max_axial_drift_angstrom"]["self_play_minus_supervised"],
        means={
            k: {m: float(np.mean([r[m] for r in rows])) for m in metrics}
            for k, rows in groups.items()
        },
        effects=effects,
        measurements=runs,
    )
