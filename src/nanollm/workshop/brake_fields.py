"""Replay the six historical gears and their five loads through the indexed fields."""

from __future__ import annotations

import base64
import gzip
from pathlib import Path

import numpy as np

from atompile import brake_design as d
from atompile import brake_scores as score
from atompile.fetch import digest

from . import cut_loads as ref

search = ref.search
sim = search.sim
loads = d.loads
STEPS = ("20fs", *loads.PANELS)
WIDTH = 5 * 128 * 16 * 8


def source():
    files = [
        Path(m.__file__) for m in (d, score, ref, search, search.x, sim, search.src, search.paired)
    ]
    files.extend([sim.NATIVE, Path(__file__), Path("scripts/workshop/brake_fields.py")])
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("Missing measurement source")
    return {str(p.relative_to(Path.cwd())) if p.is_absolute() else str(p): digest(p) for p in files}


def fields(path):
    cfg, _ = search.inputs()
    if path.is_symlink() or digest(search.src.REPORT) != cfg["fields"]:
        raise ValueError("Changed indexed fields")
    sim.native()
    search.x.reference()
    return search.src.load(cfg["fields"], path)


def evaluate(name, grid, params, step, reverse):
    if (
        step not in STEPS
        or type(reverse) is not bool
        or params[2] != 925 / sim.t.TORQUE
        or sim.t.TORQUE != score.energy.EV_TO_PN_NM
    ):
        raise ValueError("Different brake settings")
    dims = (2, 2) if step == "20fs" else (1, 1)
    if grid.shape != sim.shape(*dims):
        raise ValueError("Changed field resolution")
    d.s.number(name)
    inc = -1 if reverse else 1
    out = []
    for brake in loads.LOADS[::inc]:
        settings = params.copy()
        settings[2] = brake / sim.t.TORQUE
        if step == "1.25fs":
            values = search.paired.trace(grid, settings, reverse)
        else:
            dt = 20 if step == "20fs" else 5
            values = sim.drive(grid, settings, dt, range(d.s.N)[::inc])[::inc]
        out.append(values)
    return np.stack(out[::inc])


def estimate(name, table, step, reverse):
    params = search.x.params(name, rebuild=True)
    return evaluate(name, table.prepare(name), params, step, reverse)


def actuate(series, ordered, reverse):
    result = {w: {} for w in ordered}
    inc = -1 if reverse else 1
    for factor in (2, 1)[::inc]:
        grid = search.x.reduce_fields(series, factor, factor)
        for word in ordered[::inc]:
            params = search.x.params(word, rebuild=True)
            values = grid.prepare(word)
            for step in (STEPS[:1] if factor == 2 else STEPS[1:])[::inc]:
                raw = evaluate(word, values, params, step, reverse)
                record = score.receiver(raw)
                blob = raw.astype("<f8", copy=False).tobytes()
                result[word][step] = base64.b64encode(blob).decode("ascii")
                print(
                    "repeat" if reverse else "first", factor, word, step, record.trace, flush=True
                )
            del values
        del grid
    return result


def reference():
    cfg = d.settings()
    plan, nominal = ref.prepare(cfg["sources"][str(ref.finals.OUT)], False)
    raw = ref.m.common.read(ref.RAW, ref.LIMIT)
    if (
        len(plan["names"]) != 6
        or plan["loads"] != list(loads.LOADS)
        or plan["kernels"] != search.m.identity(False)[1]["kernels"]
    ):
        raise ValueError("Changed reference run")
    return plan, loads.join(plan["drawings"], ref.cfg.settings(), nominal, raw)


def unpack(blob):
    if type(blob) is not str or len(blob) != (WIDTH + 2) // 3 * 4:
        raise ValueError("Invalid calibration size")
    data = base64.b64decode(blob, validate=True)
    if len(data) != WIDTH or base64.b64encode(data).decode("ascii") != blob:
        raise ValueError("Changed calibration encoding")
    return np.frombuffer(data, "<f8").reshape(5, 128, 16)


def summary(plan, panels, raw):
    if (
        sorted(raw) != plan["names"]
        or sorted(panels) != plan["names"]
        or any(set(v) != set(STEPS) for v in raw.values())
    ):
        raise ValueError("Incomplete calibration")
    results = {}
    totals = {
        p: dict(accepted=0, gained=0, lost=0, passed=0, changes=0) for p in ("20fs", "paired")
    }
    for name in sorted(raw):
        series = panels[name]
        ref_rows = [score.direct(series, p) for p in loads.PANELS]
        obs = ref_rows[0].robust & ref_rows[1].robust
        if loads.robust(series) != {loads.CODE[i] for i in range(d.s.N) if (obs >> i) & 1}:
            raise ValueError("Different robust reference starts")
        estimates = {p: score.receiver(unpack(raw[name][p])) for p in STEPS}
        tested = [estimates[p] for p in loads.PANELS]
        detail = {}
        for method, pair in (("20fs", [estimates["20fs"]] * 2), ("paired", tested)):
            prediction = pair[0].robust & pair[1].robust
            common = obs & prediction
            row = totals[method]
            row["accepted"] += prediction.bit_count()
            row["passed"] += obs.bit_count()
            row["gained"] += (prediction & ~obs).bit_count()
            row["lost"] += (obs & ~prediction).bit_count()
            row["changes"] += sum(
                ((a & b) ^ (c & e)).bit_count()
                for a, b, c, e in zip(
                    pair[0].masks, pair[1].masks, ref_rows[0].masks, ref_rows[1].masks, strict=True
                )
            )
            comparison = {}
            for panel, a, b in zip(loads.PANELS, pair, ref_rows, strict=True):
                ix = d.s.flags(common)
                prediction_work = score.common(a, common)
                measured_work = score.common(b, common)
                old_work = loads.energy(
                    series, {loads.CODE[i] for i in np.flatnonzero(ix)}, panel, loads.STEPS
                )
                if not common or any(
                    abs(old_work[k] - measured_work[k]) > 1e-7
                    for k in ("uniform_fraction", "work_fraction")
                ):
                    raise ValueError("Changed direct work totals")
                trace = unpack(raw[name]["20fs" if method == "20fs" else panel])
                comparison[panel] = dict(
                    estimated=dict(
                        prediction_work, mean_torque_pN_nm=float(trace[:, ix, 11].mean())
                    ),
                    measured=dict(measured_work, mean_torque_pN_nm=old_work["mean_torque_pN_nm"]),
                    changes=[(x ^ y).bit_count() for x, y in zip(a.masks, b.masks, strict=True)],
                )
            detail[method] = dict(
                intersection=common.bit_count(), scores=score.dual(*pair), work=comparison
            )
        results[name] = dict(
            actual=score.dual(*ref_rows),
            estimates=detail,
            traces={k: x.trace for k, x in estimates.items()},
        )
    return dict(
        version="five-brake-calibration-1",
        protocol=d.PIN,
        code=source(),
        wheels=results,
        totals=totals,
        attempts=len(results) * len(STEPS) * len(loads.LOADS) * d.s.N,
        traversals=2,
    )


def run(path, phase, reserve):
    target = d.CONTROL
    tape = d.archive(target)
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or p.exists() == fresh for p in (target, tape)
    ):
        raise ValueError("Record a new control or check the original")
    plan, panels = reference()
    if phase == "check":
        recorded = d.read(target, digest(target))
        data = d.read(tape, recorded["archive"], packed=True)
    else:
        stock = fields(path)
        data = actuate(stock, plan["names"], False)
        if actuate(stock, plan["names"], True) != data:
            raise ValueError("Different indexed launch traces in reverse")
    report = summary(plan, panels, data)
    body = d.encode(data)
    if len(body) > d.LIMIT:
        raise ValueError("Oversized calibration")
    if fresh:
        search.m.f.budget(target.parent, reserve, 2 * d.LIMIT)
        search.src.write_once(tape, gzip.compress(body, mtime=0), False)
    if d.read(tape, digest(tape), packed=True) != data:
        raise ValueError("Different calibration archive")
    out = dict(report, archive=digest(tape))
    search.src.write_once(target, d.encode(out), not fresh)
    print(target, digest(target), report["attempts"], report["totals"], flush=True)
    return out
