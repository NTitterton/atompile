"""Inspect the limiting atom pair of a measured steady motor run without resimulation."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np

from atompile import resources
from atompile.fetch import digest
from nanollm.transmission.torque import COLUMNS

TEMPLATE = Path(__file__).with_name("clearance.html")
MARK = "__STEADY_EVIDENCE__"


def axis(delta):
    """Choose one orientation around the pair. All rotations keep both sites in plane."""
    x = np.asarray(delta)
    length = np.linalg.norm(x)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Undefined contact direction")
    x = x / length
    up = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    z = np.cross(x, up)
    z = z / np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


def neighborhood(pair, xyz, z, split, bonds):
    """Three bond steps on each side, without drawing a bond between the rotors."""
    i, j = pair["driver_index"], pair["follower_index"]
    delta = xyz[j] - xyz[i]
    if not (
        0 <= i < split <= j < len(z)
        and (z[i], z[j]) == (pair["driver_z"], pair["follower_z"])
        and np.allclose(delta, pair["delta_angstrom"], atol=1e-10, rtol=0)
        and math.isclose(float(np.linalg.norm(delta)), pair["distance_angstrom"], abs_tol=1e-10)
    ):
        raise ValueError("The displayed contact does not match the measurement")
    ids = np.array([i, j])
    for _ in range(3):
        edges = bonds[np.isin(bonds, ids).any(axis=1)]
        ids = np.union1d(ids, edges.ravel())
    selected = np.r_[i, j, ids[(ids != i) & (ids != j)]]
    idx = np.full(len(z), -1, dtype=int)
    idx[selected] = np.arange(len(selected))
    visible = idx[bonds]
    links = visible[(visible >= 0).all(axis=1)]
    if np.any((selected[links[:, 0]] < split) != (selected[links[:, 1]] < split)):
        raise ValueError("Inter-rotor bond")
    center = (xyz[j] + xyz[i]) / 2
    local = (xyz[selected] - center) @ axis(delta)
    return dict(
        sites=[
            [int(k), int(z[k]), int(k >= split), *v]
            for k, v in zip(selected, local.round(6).tolist(), strict=True)
        ],
        links=links.tolist(),
        center=center[:2].tolist(),
    )


def panel(path, name, row, coords, z, split, bonds):
    m = row["result"]
    hit = row["inspection"]
    data = dict(status=m["status"], failures=m["failures"], score=m["credit"])
    if hit is None:
        if m["status"] != "unseated":
            raise ValueError("Missing contact measurement")
        return data
    store = path / (name + ".npz")
    if digest(store) != hit["sha256"]:
        raise ValueError("Changed samples")
    with np.load(store, allow_pickle=False) as raw:
        frames = raw["motion"]
        steps = raw["steps"]
    index = np.flatnonzero(steps == hit["closest_step"]).item()
    if frames[index, 12] != m["min_r_over_sigma"] or frames[:, 12].min() != frames[index, 12]:
        raise ValueError("Missed the smallest reduced distance")
    pair = hit["pair"]
    if m["min_r_over_sigma"] >= 3:
        return dict(data, noninteracting=True)
    if not math.isclose(
        pair["distance_angstrom"] / pair["sigma_angstrom"], m["min_r_over_sigma"], abs_tol=1e-10
    ):
        raise ValueError("Wrong contact diameter")

    def place(x, t):
        c, s = np.cos(t), np.sin(t)
        return x @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])

    x, y = frames[index, 1:3]
    xyz = np.vstack(
        (
            place(coords[:split], x),
            place(coords[split:], y) + [m["span_angstrom"], 0.0, m["axial_angstrom"]],
        )
    )
    return dict(
        data,
        **neighborhood(pair, xyz, z, split, bonds),
        time=frames[index, 0].item(),
        angles=[x.item(), y.item()],
        force=m["peak_reaction_nn"],
        peak=hit["peak_load_step"] * m["dt_ps"],
        distance=pair["distance_angstrom"],
        sigma=pair["sigma_angstrom"],
        reduced=m["min_r_over_sigma"],
        span=m["span_angstrom"],
        axial=m["axial_angstrom"],
    )


def inspect(folder, report):
    if tuple(report["columns"]) != COLUMNS or report["version"] != "nanollm-steady-v1":
        raise ValueError("Expected the columns of a steady torque run")
    result = {
        k: report[k]
        for k in ("panel", "pitches", "max_dt_ps", "edit", "source", "unchanged", "installation")
    }
    for name in ("opening", "proposed"):
        if name not in report:
            continue
        entry = report[name]
        path = folder / name
        file = path / "rotors.npz"
        if digest(file) != entry["geometry_sha256"]:
            raise ValueError("Changed atom coordinates")
        with np.load(file, allow_pickle=False) as g:
            z, split, bonds, points = (
                g[k] for k in ("atomic_numbers", "driver_count", "bonds", "local_angstrom")
            )
        cut = int(split.item())
        flat = np.rint(points[:, :2] * 100)
        if not np.isfinite(flat).all() or abs(flat).max() > 32767:
            raise ValueError("Cannot display these coordinates")
        package = {k: entry[k] for k in ("machine", "passes", "score", "sites")}
        result[name] = dict(
            package,
            split=cut,
            plan=base64.b64encode(flat.astype("<i2").tobytes()).decode("ascii"),
            cases={
                k: panel(path, k, row, points, z, cut, bonds) for k, row in entry["cases"].items()
            },
        )
    result["notice"] = resources.MOORE_NOTICE.read_text()
    return result


def write(folder, report, path):
    encoded = json.dumps(
        inspect(folder, report), ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    encoded = encoded.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    page = TEMPLATE.read_text()
    if page.count(MARK) != 1:
        raise ValueError("Invalid contact viewer")
    with path.open("x", encoding="utf8") as out:
        out.write(page.replace(MARK, encoded))
