"""Whole atom checks of submitted tooth patterns at three angle resolutions."""

from __future__ import annotations

import gzip
import hashlib
import math
import os
from collections import Counter
from dataclasses import astuple
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import tooth_patterns as p

t, m = p.t, p.m
PICK = "8ab47c0bda843fd3fff4a8881b5546b4b8ac46781e8b5db8fa514bf3dddf31b6"
REPORT = Path("reports/tooth-scan.json")
RAW = Path("reports/tooth-scan.json.gz")
ROOT = Path("runs/tooth-scan")
BISECTIONS = 32
FIELDS = ("reason", "lag", "input_pN_nm", "ticks", "gap", "support_nN", "imbalance_pN_nm")
BATCH = 16


def resolutions():
    v = t.settings()
    a = v["per_pitch"]
    b, c = v["refinement"]
    if c != 2 * b or b != 2 * a:
        raise ValueError("Expected nested angular grids")
    return a, b, c


def finish(mesh, turns, grid, fields, sign):
    """Resolve all valid load zeros by evaluating the full kernel at each midpoint."""
    period = mesh.follower.period
    idx = t.bracket(grid, fields, sign, period)
    result = [t.Point(t.STOPS[-i - 1]) if i < 0 else None for i in idx]
    usable = np.flatnonzero(idx >= 0)
    if len(usable):
        j = idx[usable]
        lo, hi = grid[j], grid[j + 1]
        turns = turns[usable]
        target = t.torque(sign) / t.TORQUE
        for _ in range(BISECTIONS):
            mid = (lo + hi) * 0.5
            vals = mesh.contacts(t.coordinates(mesh, turns, mid))[:, 5] + target
            if not np.all(np.isfinite(vals)):
                raise ValueError("Invalid torque")
            lo, hi = np.where(vals > 0, mid, lo), np.where(vals > 0, hi, mid)
        roots = (lo + hi) * 0.5
        points = mesh.contacts(t.coordinates(mesh, turns, roots))
        for k, r, v in zip(usable, roots, points, strict=True):
            result[k] = t.reading(r, v, sign)
    return result


def portion(mesh, turns, refine):
    lags = t.lag_grid(refine)
    fields = mesh.contacts(t.coordinates(mesh, turns[:, None], lags))
    panels = []
    for sign in t.SIGNS:
        pts = (
            finish(mesh, turns, lags, fields, sign)
            if refine
            else t.interpolate(lags, fields, sign, mesh.follower.period)
        )
        panels.append([list(astuple(point)) for point in pts])
    return list(map(list, zip(*panels, strict=True)))


def header(plan, kernel=None):
    return dict(
        version="tooth-scan-1",
        patterns=PICK,
        summary=plan["summary"],
        specification=t.PIN,
        columns=list(FIELDS),
        signs=list(t.SIGNS),
        bisections=BISECTIONS,
        resolutions=list(resolutions()),
        sources={
            **t.sources(),
            "patterns": p.digest(Path(p.__file__)),
            "scan": p.digest(Path(__file__)),
        },
        contact_kernel=kernel or p.digest(t.parts.LIBRARY),
    )


def file(root, name, step):
    if name != p.ORIGINAL:
        p.number(name)
    if step not in resolutions()[::2]:
        raise ValueError("Compute each angle just once")
    return root / f"{name}.{step}.json"


def write_once(path, raw, repeat):
    if path.is_symlink() or repeat and not path.is_file():
        raise ValueError("Missing or redirected recording")
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent) as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, path)
    if path.read_bytes() != raw:
        raise ValueError("Different contact readings")


def checked(data):
    if not isinstance(data, list) or len(data) != len(FIELDS):
        raise ValueError("Invalid equilibrium fields")
    q = t.Point(*data)
    if q.reason in t.STOPS[:4]:
        if any(v is not None for v in data[1:]):
            raise ValueError("Unexpected values for a missing seat")
        return q
    if (
        q.reason not in (None, *t.STOPS[4:])
        or type(q.ticks) is not int
        or any(type(x) not in (float, int) or not math.isfinite(x) for x in data[1:])
        or q.support_nN < 0
        or q.gap < 0
        or abs(q.lag) > t.settings()["lag_max"]
    ):
        raise ValueError("Invalid recorded equilibrium")
    return q


def validate(pairs, step):
    if step not in resolutions() or len(pairs) != m.N * step or any(len(row) != 2 for row in pairs):
        raise ValueError("Wrong angle or load count")
    for row in pairs:
        for sign, data in zip(t.SIGNS, row, strict=True):
            q = checked(data)
            if q.ticks is None:
                continue
            v = t.settings()
            code = round((q.input_pN_nm - t.torque(sign) / 2) * v["drive_ticks_per_pN_nm"])
            reason = None
            if q.gap < v["limit_gap"]:
                reason = "gap"
            elif abs(q.lag) > v["limit_phase"]:
                reason = "phase"
            elif q.support_nN > v["support_nN"]:
                reason = "support"
            if q.ticks != code or reason != q.reason or abs(q.imbalance_pN_nm) > 1e-5:
                raise ValueError("Different error or large residual at the torque zero")


def compare(pairs, table, name):
    """Compare each entry, retaining differences in the integer units used to select."""
    if name == p.ORIGINAL:
        return None
    expected = p.entries(table, name)
    actual = [checked(pt).entry() for row in pairs for pt in row]
    diffs = []
    for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
        if a != b:
            diffs.append([i // 2, t.SIGNS[i % 2], a, b])
    return diffs


def simulate(task):
    folder, name, step, repeat, reserve = task
    path = file(folder, name, step)
    if repeat and not path.is_file():
        raise ValueError("Missing first run")
    m.f.budget(folder, reserve, 4_000_000)
    mesh, _ = p.assembly(name)
    if not p.eligible(name):
        raise ValueError("Invalid assembly")
    angles = np.arange(m.N * step) / step
    rows = []
    for start in range(0, len(angles), BATCH):
        rows.extend(portion(mesh, angles[start : start + BATCH], step != resolutions()[0]))
    validate(rows, step)
    write_once(path, m.c.encode(rows), repeat)
    return f"{name}.{step}", p.digest(path)


def lineup(plan):
    return [key for key, desc in plan["drawings"].items() if desc["eligible"]]


def jobs(plan):
    return [(name, step) for step in resolutions()[::2] for name in lineup(plan)]


def read_table(root, plan):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected repeated scan")
    expected = {file(root, *v).name for v in jobs(plan)} | {
        "INPUTS.json",
        "PASS.json",
        "REPEATED.json",
    }
    if {x.name for x in root.iterdir()} != expected or any(
        not x.is_file() or x.is_symlink() for x in root.iterdir()
    ):
        raise ValueError("Unexpected contact files")
    keys = {f"{k}.{n}": p.digest(file(root, k, n)) for k, n in jobs(plan)}
    for name, doc in (("INPUTS", header(plan)), ("PASS", keys), ("REPEATED", keys)):
        write_once(root / (name + ".json"), m.c.encode(doc), True)
    return {
        k: {str(n): m.s.read(file(root, k, n)) for n in resolutions()[::2]} for k in lineup(plan)
    }


def metrics(pairs, step):
    validate(pairs, step)
    readings = [checked(q) for row in pairs for q in row]
    misses, loss = p.exact_score([q.entry() for q in readings])
    usable = [q for q in readings if q.reason is None]
    return dict(
        total=len(readings),
        misses=misses,
        stops=dict(Counter(q.reason for q in readings if q.reason)),
        squared_ticks=loss,
        rms_pN_nm=math.sqrt(loss / len(usable)) / t.settings()["drive_ticks_per_pN_nm"]
        if usable
        else None,
        worst_pN_nm=max(
            (abs(q.ticks) / t.settings()["drive_ticks_per_pN_nm"] for q in usable), default=None
        ),
        peak_support_nN=max((q.support_nN for q in usable), default=None),
        min_gap=min((q.gap for q in usable), default=None),
        peak_lag=max((abs(q.lag) for q in usable), default=None),
        residual_pN_nm=max((abs(q.imbalance_pN_nm) for q in usable), default=None),
        signed=[
            dict(
                misses=sum(q.reason is not None for q in group),
                loss=sum(q.ticks**2 for q in group if q.reason is None),
            )
            for group in (readings[::2], readings[1::2])
        ],
    )


def analyze(plan, readings, kernel=None):
    table = t.restore()
    if set(readings) != set(lineup(plan)):
        raise ValueError("Missing drawings")
    a, b, c = resolutions()
    result = {}
    for key, panel in readings.items():
        if set(panel) != {str(a), str(c)}:
            raise ValueError("Missing grid")
        main = panel[str(a)]
        direct = panel[str(c)]
        summaries = {
            str(n): metrics(values, n) for n, values in ((a, main), (b, direct[::2]), (c, direct))
        }
        result[key] = dict(grids=summaries, differences=compare(main, table, key))
    goal = [plan["motion"]["period-" + str(d)] for d in (1, 16)]
    comparisons = {}
    for n in resolutions():
        ctrl, free = [result[name]["grids"][str(n)] for name in goal]
        diff = free["misses"] - ctrl["misses"]
        denominator = ctrl["rms_pN_nm"]
        comparisons[str(n)] = dict(
            misses_change=diff,
            rms_change_percent=100 * (free["rms_pN_nm"] / denominator - 1)
            if not diff and denominator
            else None,
        )
    return dict(
        **header(plan, kernel),
        unavailable=sorted(set(plan["drawings"]) - set(readings)),
        reading_sha256=hashlib.sha256(m.c.encode(readings)).hexdigest(),
        per_drawing=result,
        comparison=comparisons,
    )


def archive(plan, measurements, summary, raw, reserve):
    if any(x.exists() or x.is_symlink() for x in (summary, raw)):
        raise ValueError("Use new scan files")
    doc = analyze(plan, measurements)
    body = m.c.encode(measurements)
    if len(body) >= 38_000_000:
        raise ValueError("Large measurement archive")
    m.f.budget(raw.parent, reserve, len(body))
    write_once(raw, gzip.compress(body, compresslevel=9, mtime=0), False)
    doc["archive"] = p.digest(raw)
    write_once(summary, m.c.encode(doc), False)


def verify(plan, summary, raw):
    if summary.is_symlink() or raw.is_symlink() or m.s.read(summary)["archive"] != p.digest(raw):
        raise ValueError("Different contact archive")
    with gzip.open(raw) as f:
        body = f.read(38_000_000)
    import json

    if len(body) >= 38_000_000:
        raise ValueError("Large measurement archive")
    values = json.loads(body)
    kernel = m.s.read(summary)["contact_kernel"]
    if len(kernel) != 64 or set(kernel) - set("0123456789abcdef"):
        raise ValueError("Invalid solver identity")
    result = dict(**analyze(plan, values, kernel), archive=p.digest(raw))
    if body != m.c.encode(values) or summary.read_bytes() != m.c.encode(result):
        raise ValueError("Different contact readings")
    return result
