"""Which part of a single-cut torque change comes from reseating the follower?

Exploratory windows are selected from measured in-grid changes. The raw kernel
can also evaluate the other drawing at a fixed lag, off equilibrium.
"""

from __future__ import annotations

import gzip
import hashlib
import math
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import tooth_change as audit

from . import tooth_scan as scan

m, p, t = scan.m, scan.p, scan.t
SUMMARY = Path("reports/tooth-change.json")
RECORDS = Path("reports/tooth-change.json.gz")
COUNT = Path("reports/tooth-counts.json")
VERIFIED = "d29c2d316c1ea2220544eeec2a7099e8d0247be5f7a325fe2c3ca1422764aea2"
BISECTIONS = 36
FINE = 5601
OFFSETS = tuple(range(-4, 5))


def selection():
    """Locate the largest increase in squared error in each sign for each substitution."""
    if p.digest(COUNT) != VERIFIED:
        raise ValueError("Reproduce the substitution census first")
    summary = m.s.read(COUNT)
    plan = p.restore(scan.PICK)
    pattern = plan["best"]["16"]["name"]
    cutoff = plan["best"]["1"]["squared_ticks"]
    ranks = summary["single_edits"][pattern]
    variants = [
        (i, j)
        for i, row in enumerate(ranks["loss"])
        for j, loss in enumerate(row)
        if loss >= cutoff and ranks["shift_A"][i][j] <= t.settings()["max_shift_A"]
    ]
    if variants != [(8, 2), (9, 2)] or pattern[8:10] != "33":
        raise ValueError("Unexpected important teeth")
    table = t.restore()
    cases = []
    before = np.array(p.entries(table, pattern), dtype=np.int64).reshape(-1, 2)
    for site, digit in variants:
        name = changed(pattern, site, digit)
        after = np.array(p.entries(table, name), dtype=np.int64).reshape(-1, 2)
        inc = after**2 - before**2
        for col, sign in enumerate(t.SIGNS):
            index = int(inc[:, col].argmax())
            cases.append(
                dict(
                    site=site,
                    sign=sign,
                    index=index,
                    before=int(before[index, col]),
                    after=int(after[index, col]),
                )
            )
    return pattern, cases


def changed(pattern, site, digit):
    p.number(pattern)
    if type(site) is not int or not 0 <= site < 16 or type(digit) is not int or not 0 <= digit < 4:
        raise ValueError("Need an original index and one of the four cuts")
    return pattern[:site] + str(digit) + pattern[site + 1 :]


def landscape(grid, values, load, period):
    """Stable and unstable torque crossings inside the allowed span connected to zero."""
    h = len(grid) // 2
    if (
        len(grid) < 3
        or len(grid) % 2 != 1
        or values.shape != (len(grid), 8)
        or not np.isfinite(values).all()
        or not np.isfinite(grid).all()
        or grid[h] != 0
        or not (np.diff(grid) > 0).all()
        or not math.isfinite(load)
        or not math.isfinite(period)
        or period <= 0
    ):
        raise ValueError("Invalid stationary profile")
    cfg = t.settings()
    ok = (values[:, 0] < cfg["seat_energy_eV"]) & (values[:, 7] > cfg["seat_gap"])
    if not ok[h]:
        return None
    allowed = ok.copy()
    allowed[h:] = np.logical_and.accumulate(ok[h:])
    allowed[h::-1] = np.logical_and.accumulate(ok[h::-1])
    idx = np.flatnonzero(allowed)
    net = values[:, 5] + load
    # Skip exact zero samples once. Two equal values along a flat interval
    # cannot select a unique restoring root.
    if (allowed[1:] & allowed[:-1] & (net[:-1] == 0) & (net[1:] == 0)).any():
        raise ValueError("Nonisolated torque root")
    nz = idx[net[idx] != 0]
    intervals = [
        (int(i), int(j), bool(net[i] > 0))
        for i, j in zip(nz[:-1], nz[1:], strict=True)
        if np.signbit(net[i]) != np.signbit(net[j])
    ]
    energy = values[:, 0] - load * period * grid
    sampled = int(idx[np.argmin(energy[idx])])
    return dict(bounds=[int(idx[0]), int(idx[-1])], nearest=sampled, brackets=intervals)


def roots(mesh, turn, sign, grid, shape):
    if shape is None or not shape["brackets"]:
        return []
    rows = shape["brackets"]
    lo = grid[[i for i, j, s in rows]]
    hi = grid[[j for i, j, s in rows]]
    stable = np.array([s for i, j, s in rows])
    load = t.torque(sign) / t.TORQUE
    for _ in range(BISECTIONS):
        mid = (lo + hi) / 2
        torque = mesh.contacts(t.coordinates(mesh, turn, mid))[:, 5] + load
        take = (torque > 0) == stable
        lo = np.where(take, mid, lo)
        hi = np.where(take, hi, mid)
    poses = (lo + hi) / 2
    values = mesh.contacts(t.coordinates(mesh, turn, poses))
    out = []
    for lag, field, flag in zip(poses, values, stable, strict=True):
        q = t.reading(lag, field, sign)
        if abs(q.imbalance_pN_nm) > 1e-5:
            raise ValueError("Torque root not resolved")
        energy = float(field[0] - load * mesh.follower.period * lag)
        out.append(dict(stable=bool(flag), potential_eV=energy, **asdict(q)))
    return out


def scan_one(mesh, turn, sign):
    width = t.settings()["lag_max"]
    grid = np.linspace(-width, width, FINE)
    grid[len(grid) // 2] = 0.0
    fields = mesh.contacts(t.coordinates(mesh, turn, grid))
    depths = {}
    for stride in (8, 4, 2, 1):
        lags = grid[::stride]
        sub = fields[::stride]
        profile = landscape(lags, sub, t.torque(sign) / t.TORQUE, mesh.follower.period)
        if stride == 8:
            q = t.interpolate(lags, sub[None], sign, mesh.follower.period)[0]
        else:
            q = scan.finish(mesh, np.array([turn]), lags, sub[None], sign)[0]
        crossings = roots(mesh, turn, sign, lags, profile)
        depths[str(len(lags))] = dict(
            selected=asdict(q),
            roots=crossings,
            profile=profile,
            field_sha256=hashlib.sha256(np.asarray(sub, dtype="<f8").tobytes()).hexdigest(),
        )
    return depths


@lru_cache(maxsize=1)
def patches():
    return t.split_mesh(p.partition())[1]


def forces(mesh, tip, turn, lag):
    """Check both holding moments by differentiating the bare energy at fixed axes."""
    pose = t.coordinates(mesh, turn, lag)
    raw = mesh.contacts(pose)
    sub = tip.contacts(pose)
    h = 1e-5
    pairs = np.tile(pose, (8, 1))
    pairs[0:4, 0] += np.array([h, -h, h / 2, -h / 2])
    pairs[4:, 1] += np.array([h, -h, h / 2, -h / 2])
    u = mesh.contacts(pairs)[:, 0].reshape(2, 4)
    slopes = np.column_stack(((u[:, 0] - u[:, 1]) / (2 * h), (u[:, 2] - u[:, 3]) / h)) * t.TORQUE
    estimate = (4 * slopes[:, 1] - slopes[:, 0]) / 3
    return dict(
        total_pN_nm=(-raw[4:6] * t.TORQUE).tolist(),
        group_pN_nm=(-sub[4:6] * t.TORQUE).tolist(),
        derivatives_pN_nm=slopes.tolist(),
        estimate_pN_nm=estimate.tolist(),
        gap=float(raw[7]),
        support_nN=t.support(raw),
        energy_eV=float(raw[0]),
    )


def trial(pattern, case, delta):
    turn = case["index"] / 16 + delta / 128
    i = case["site"]
    records = []
    for k in range(4):
        name = changed(pattern, i, k)
        if not p.eligible(name):
            raise ValueError("Rejected substitution")
        mesh, info = p.assembly(name)
        responses = scan_one(mesh, turn, case["sign"])
        records.append(dict(name=name, drawing=info["follower"], responses=responses))
    lags = [q["responses"][str(FINE)]["selected"]["lag"] for q in records]
    for k, q in enumerate(records):
        mesh = p.assembly(q["name"])[0]
        q["at_lags"] = [
            forces(mesh, patches()[i][k], turn, lag) if lag is not None else None for lag in lags
        ]
    return dict(case=case, offset=delta, turn=turn, cuts=records)


def run(options):
    pattern, cases = selection()
    items = []
    for case in cases:
        for k in OFFSETS:
            items.append(trial(pattern, case, k))
        print(case["site"], case["sign"], len(items), flush=True)
    raw = m.c.encode(items)
    if len(raw) > 6_000_000:
        raise ValueError("Unexpected windows")
    header = dict(
        version="tooth-change-1",
        census=VERIFIED,
        patterns=scan.PICK,
        config=t.PIN,
        sources={
            **t.sources(),
            **{q.__name__: p.digest(Path(q.__file__)) for q in (p, scan, audit)},
        },
        implementation=p.digest(Path(__file__)),
        kernel=p.digest(t.parts.LIBRARY),
        observations=hashlib.sha256(raw).hexdigest(),
        bisections=BISECTIONS,
        pattern=pattern,
        cases=cases,
    )
    doc = dict(**header, **audit.analyze(pattern, cases, items))
    m.f.budget(options.out.parent, options.reserve_gb, len(raw) + 600_000)
    if options.record and any(
        path.exists() or path.is_symlink() for path in (options.out, options.readings)
    ):
        raise ValueError("Use fresh files")
    if options.verify:
        with gzip.open(options.readings) as fp:
            if fp.read(len(raw) + 1) != raw:
                raise ValueError("Different responses")
    else:
        scan.write_once(options.readings, gzip.compress(raw, compresslevel=9, mtime=0), False)
    doc["archive"] = p.digest(options.readings)
    scan.write_once(options.out, m.c.encode(doc), options.verify)
    print(p.digest(options.out), p.digest(options.readings))
