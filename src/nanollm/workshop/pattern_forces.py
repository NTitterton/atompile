"""Rigid signed torque sweeps at one mounting, retaining every local response."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from atompile import pattern_costs as costs

from . import pattern_inputs as inputs

game, t, m, p = costs.game, inputs.t, inputs.m, inputs.p
CAP = 10_000_000
FIXED = Path("reports/pattern-pilot.json")
DIRECT = Path("reports/pattern-checks.json")
PICKS = Path("reports/pattern-choices.json")
REPORTS = {part: Path(f"reports/pattern-{part}.json") for part in game.PARTS}


def check():
    plan = inputs.settings()
    cfg = t.settings()
    if (
        (plan["angles"], plan["lag_samples"], plan["rounding"])
        != (costs.ANGLES, cfg["lag_points"], costs.TICKS)
        or plan["clip_pN_nm"] * costs.TICKS != costs.CLIP
        or plan["miss_pN_nm"] * costs.TICKS != costs.MISS
        or plan["illegal_pN_nm"] * costs.TICKS != costs.ILLEGAL
        or plan["scale_pN_nm"] * costs.TICKS != costs.SCALE
        or cfg["drive_ticks_per_pN_nm"] != costs.TICKS
        or cfg["scale"] != 1
    ):
        raise ValueError("Different score")
    return cfg


def coords(mesh, location, turn, lag):
    span, axial, register, _ = location
    return mesh.poses(turn, register + np.asarray(lag), span / 1000, axial / 1000)


def first(lags, fields, loads, period):
    """One torque bracket per assignment and signed load, with explicit stop codes."""
    cfg = t.settings()
    if (
        lags.ndim != 1
        or len(lags) < 3
        or len(lags) % 2 != 1
        or lags[len(lags) // 2] != 0
        or not np.isfinite(lags).all()
        or not (np.diff(lags) > 0).all()
        or fields.ndim != 3
        or fields.shape[1:] != (len(lags), 8)
        or not 1 <= len(fields) <= 256
        or not np.isfinite(fields).all()
        or not np.isfinite(period)
        or period <= 0
        or loads.ndim != 1
        or not 1 <= len(loads) <= 38
        or loads.dtype.kind != "i"
        or ((loads < -1150) | (loads > 1150) | (np.abs(loads) < 700)).any()
    ):
        raise ValueError("Unexpected torque scan")
    mid = len(lags) // 2
    energy = fields[:, :, 0]
    ok = (energy < cfg["seat_energy_eV"]) & (fields[:, :, 7] > cfg["seat_gap"])
    ok[:, mid:] = np.logical_and.accumulate(ok[:, mid:], axis=1)
    ok[:, mid::-1] = np.logical_and.accumulate(ok[:, mid::-1], axis=1)
    load = loads / t.TORQUE
    best = np.empty((len(fields), len(load)), dtype=np.int64)
    # Limit temporary arrays. Never discard neighboring wells, even with disjoint valid intervals.
    masked = np.where(ok, energy, np.inf)
    for start in range(0, len(load), 4):
        sel = slice(start, start + 4)
        e = masked[:, None, :] - (load[sel, None] * period) * lags
        best[:, sel] = np.argmin(e, axis=2)
    j = np.clip(best, 1, len(lags) - 2)
    row = np.arange(len(fields))[:, None]

    def net(k):
        return fields[row, k, 5] + load

    lo = j - (net(j) <= 0)
    inside = ok[row, j - 1] & ok[row, j + 1] & (net(j - 1) >= 0) & (net(j + 1) <= 0)
    slope = net(lo) > net(lo + 1)
    return np.select([~ok[:, mid, None], best != j, ~inside, ~slope], [-1, -2, -3, -4], lo)


def entries(lag, fields, loads):
    cfg = t.settings()
    ticks = np.rint((-fields[..., 4] * t.TORQUE - loads / 2) * costs.TICKS)
    support = np.linalg.norm(fields[..., 1:4], axis=-1) * t.FORCE
    reasons = [
        fields[..., 7] < cfg["limit_gap"],
        abs(lag) > cfg["limit_phase"],
        support > cfg["support_nN"],
    ]
    selected = np.select(reasons, [costs.MIN + i for i in (4, 5, 6)], ticks)
    if (
        not np.isfinite(selected).all()
        or not np.isfinite(lag).all()
        or not np.isfinite(fields).all()
        or (abs(ticks[~np.logical_or.reduce(reasons)]) > costs.MAX).any()
    ):
        raise ValueError("Bad equilibrium or raw torque")
    return selected.astype("<i4")


def interpolate(lags, fields, loads, period):
    loads = np.asarray(loads)
    lo = first(lags, fields, loads, period)
    rows, cols = np.nonzero(lo >= 0)
    j = lo[rows, cols]
    a, b = fields[rows, j], fields[rows, j + 1]
    applied = loads[cols]
    target = applied / t.TORQUE
    u = (a[:, 5] + target) / ((a[:, 5] + target) - (b[:, 5] + target))
    if not ((u >= 0) & (u <= 1)).all():
        raise ValueError("Escaped torque bracket")
    lag = lags[j] + u * (lags[j + 1] - lags[j])
    value = a + u[:, None] * (b - a)
    result = np.where(lo < 0, costs.MIN - 1 - lo, 0).astype("<i4")
    result[rows, cols] = entries(lag, value, applied)
    costs.valid(result)
    return result


@lru_cache(maxsize=1)
def meshes():
    return t.split_mesh(p.partition())


@lru_cache(maxsize=5)
def choices(n):
    return np.asarray(list(product(range(4), repeat=n)), dtype=int)


def field(location, turn, lags):
    base, bands = meshes()
    if location[0] / 1000 - base.driver.radius - 32 <= 10.2:
        raise ValueError("Core not guaranteed clear")
    poses = coords(base, location, turn, lags)
    fixed = base.contacts(poses)
    patches = {}
    for j, group in enumerate(bands):
        if t.distant(group, poses):
            continue
        values = np.stack([g.contacts(poses) for g in group])
        if not (values[:, :, 7] == 1000).all():
            patches[j] = values
        elif (values[:, :, :6] != 0).any() or not (values[:, :, 6] == 1000).all():
            raise ValueError("Ambiguous empty scope")
    scope = tuple(patches)
    costs.expansion(scope)
    return scope, t.combine(fixed, patches, choices(len(scope)))


def measure(part, i):
    if part == "pilot" and i != 0:
        raise ValueError("Only one control")
    loc = game.PILOT if part == "pilot" else game.placement(part, i)
    loads = costs.torques(part)
    lags = t.lag_grid()
    period = meshes()[0].follower.period
    sites, readings = [], []
    for j in range(costs.ANGLES):
        tooth, f = field(loc, (2 * j + loc[3]) / 32, lags)
        sites.append(tooth)
        readings.append(interpolate(lags, f, loads, period))
        del f
    return costs.Panel(part, tuple(sites), np.vstack(readings))


def source():
    return dict(
        inputs=inputs.PIN,
        kernel=p.digest(t.parts.LIBRARY),
        force=p.digest(Path(__file__)),
        **inputs.modules(costs),
    )


def compare(x, y, slop=1):
    if x.shape != y.shape:
        raise ValueError("Different grids")
    costs.valid(x)
    costs.valid(y)
    stopped = (x < -costs.MAX) | (y < -costs.MAX)
    d = abs(x.astype(np.int64) - y.astype(np.int64))
    if d.max() > slop or d[stopped].any():
        raise ValueError("Different equilibrium or stop")
    return dict(
        total=x.size,
        stops=int(stopped.sum()),
        different=int((d != 0).sum()),
        maximum_ticks=int(d.max()),
    )


def direct(loc, name, loads):
    mesh = p.assembly(name)[0]
    lags = t.lag_grid()
    groups = []
    for i in range(0, 256, 8):
        turns = (np.arange(i, i + 8) * 2 + loc[3]) / 32
        values = mesh.contacts(coords(mesh, loc, turns[:, None], lags))
        groups.append(interpolate(lags, values, loads, mesh.follower.period))
    return np.vstack(groups)


def pilot(pin):
    check()
    inputs.restore(pin)
    panel = measure("pilot", 0)
    rows = t.restore()
    if tuple(tuple(x["teeth"]) for x in rows) != panel.sites:
        raise ValueError("Different interacting groups")
    original = np.asarray(
        [[costs.encode(y) for y in v] for x in rows for v in zip(*x["ticks"], strict=True)],
        dtype="<i4",
    )
    exact = compare(panel.ticks, original, 0)
    word = game.NOMINAL["nominal-indexed"]
    intact = direct(game.PILOT, word, costs.torques("pilot"))
    return dict(
        source=source(),
        ledger=pin,
        control=p.digest(t.SUMMARY),
        info=panel.info(),
        sha256=hashlib.sha256(panel.pack()).hexdigest(),
        original=exact,
        word=word,
        intact=compare(panel.at(word), intact),
    )
