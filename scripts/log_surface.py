"""Repeat the frozen Fast Turns integrator in coordinates set by log energy."""

from __future__ import annotations

import argparse
import ctypes
import io
import json
import math
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import fast_tables as raw
import numpy as np
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot

cf, fe, ft = raw.cf, raw.fe, raw.ft
PLAN = Path("configs/scan-rewards.json")
PIN = "1611cb3b313ee8c43c60edd065e34aa81fde22664a7057e8152c52dcc4605533"
TABLE = Path("examples/drive/log-turns.parquet")
REPORT = Path("reports/log-turns.json")
KERNEL = "7f6c0a681c6ef0c17ea85315eee358b0b5cdb012aad9b0a6a9c2e11fb2d2edc3"


def protocol():
    doc = json.loads(PLAN.read_bytes())
    if (
        digest(PLAN) != PIN
        or doc["baseline"] != raw.PIN
        or digest(raw.RECEIPT) != doc["baseline_measurements"]
        or digest(ft.CODE) != KERNEL
        or doc["kernel"] != KERNEL
        or doc["coordinates"]["floor_ev"] != 0.5
        or doc["coordinates"]["clamp"] != [-20, 40]
    ):
        raise ValueError("Changed interpolation protocol")
    return doc


def log_energy(energy):
    """Fixed operations on both CPUs. Native vector log differs by a few ulps."""
    # Reduce x = m * 2**k with m in [1/sqrt(2),sqrt(2)). Then |t| < 0.172.
    # log(m) = 2(t + t**3/3 + ...). The omitted terms total less than 1e-19.
    m, k = np.frexp(energy)
    below = m < math.sqrt(0.5)
    m = np.where(below, 2.0 * m, m)
    k = k - below.astype(k.dtype)
    t = (m - 1.0) / (m + 1.0)
    power = t * t
    p = 1.0 / 23.0
    for i in range(21, 0, -2):
        p = 1.0 / i + power * p
    return (k * float.fromhex("0x1.62e42fefa39efp-1")) + (2.0 * t) * p


def transform(samples):
    """Map the energy and its five derivatives to log space using one common zero."""
    z = np.array(samples, dtype=np.float64, copy=True)
    if (
        z.ndim < 2
        or z.shape[-1] != 8
        or not z.size
        or not np.isfinite(z).all()
        or (z[..., 6:] < 0).any()
    ):
        raise ValueError("Invalid contact field")
    ref = float(z[..., 0].min()) - 0.5
    energy = z[..., 0] - ref
    z[..., 0] = log_energy(energy)
    z[..., 1:6] /= energy[..., None]
    return z, ref


# Only the field accessor changes. Use the byte-pinned C source so seating, time
# integration, stop criteria and work accounting stay identical in this ablation.
INVERSE = """
/* Argument reduction to +/- log(2)/2, then a degree-16 Taylor series.
   Evaluate the same order on both CPUs. Contraction is disabled. */
double unscale(double z) {
    const double ln2=0x1.62e42fefa39efp-1;
    int k=(int)round(z/ln2);
    double x=z-k*ln2;
    double p=1.;
    for (int i=16; i>0; i--) p=1.+(x*p)/i;
    return ldexp(p,k);
}
static Point restored(const Grid *g, double q, double e) {
    Point f=field(g,q,e);
    double w=unscale(fmin(40., fmax(-20., f.energy)));
    return (Point){w + REFERENCE, w*f.motor, w*f.torque, w*f.radial, w*f.axial, f.gap};
}
#define field restored
"""


@lru_cache(maxsize=4)
def kernel(ref):
    """Each scan has its own immutable reference energy. No shared mutable C state."""
    if type(ref) is not float or not math.isfinite(ref) or digest(ft.CODE) != KERNEL:
        raise ValueError("Invalid reference or changed source")
    cc = shutil.which(os.environ.get("CC", "cc"))
    if not cc:
        raise ValueError("Set CC to a C11 compiler")
    code = ft.CODE.read_text()
    i = code.index("static int valid(")
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "grid.c"
        target = source.with_suffix(".so")
        source.write_text(code[:i] + INVERSE.replace("REFERENCE", ref.hex()) + code[i:])
        subprocess.run([cc, *ft.FLAGS, str(source), "-lm", "-o", str(target)], check=True)
        lib = ctypes.CDLL(str(target))
    lib.unscale.argtypes = [ctypes.c_double]
    lib.unscale.restype = ctypes.c_double
    for key in ("fast_inspect", "fast_drive"):
        original = getattr(ft.kernel(), key)
        new = getattr(lib, key)
        new.argtypes = original.argtypes
        new.restype = original.restype
    return lib


def edge(t, start, stop, force, step):
    """Hermite minus the straight chord, and derivative per grid interval."""
    chord = stop[..., 0] - start[..., 0]
    a = -step * start[..., force] - chord
    b = chord + step * stop[..., force]
    blend = (1 - t) * a + t * b
    return t * (1 - t) * blend, (1 - 2 * t) * blend + t * (1 - t) * (b - a)


def translate(grid, x, y, step, pair):
    """Value and slopes at fractional grid indices x and y on the spacing and axial axes."""
    if step not in (0.15, 0.25) or not isinstance(pair, ft.Pair):
        raise ValueError("Unknown grid")
    out = ft.mix(grid, x, y).copy()
    x, y = min(24.0, max(0.0, x)), min(12.0, max(0.0, y))
    i, j = min(23, int(x)), min(11, int(y))
    u, v = x - i, y - j
    a, b = grid[i, j], grid[i, j + 1]
    c, d = grid[i + 1, j], grid[i + 1, j + 1]
    x0, dx0 = edge(u, a, c, 1, step)
    x1, dx1 = edge(u, b, d, 1, step)
    y0, dy0 = edge(v, a, b, 3, 1.0)
    y1, dy1 = edge(v, c, d, 3, 1.0)
    correction = (1 - v) * x0 + v * x1 + (1 - u) * y0 + u * y1
    out[..., 0] += correction
    dx = (
        (c[..., 0] - a[..., 0]) * (1 - v)
        + (d[..., 0] - b[..., 0]) * v
        + (1 - v) * dx0
        + v * dx1
        + y1
        - y0
    )
    dy = (
        (b[..., 0] - a[..., 0]) * (1 - u)
        + (d[..., 0] - c[..., 0]) * u
        + (1 - u) * dy0
        + u * dy1
        + x1
        - x0
    )
    out[..., 1] = -dx / step
    out[..., 3] = -dy
    # q=alpha/a and e=q+(beta-beta0)/b. Only q is periodic.
    dq = (np.roll(correction, -1, axis=0) - np.roll(correction, 1, axis=0)) * (ft.STEPS / 2)
    de = np.gradient(correction, axis=1) / 0.015
    out[..., 4] -= (dq + de) / pair.a
    out[..., 5] -= de / pair.b
    return out


def screen(pair, span, data, ref, scale=1.0):
    f = ft.Screen(pair, span, data, scale=scale)
    f._kernel = kernel(ref)
    return f


def estimate(original, mesh, pair, cases):
    spans, step = cf.spans(mesh), cf.spacing(mesh)
    fields, ref = transform(original)
    result = np.empty((*fe.SHAPE[1:3], *fe.SHAPE[4:], 9))
    ticks = clipped = 0
    for i in range(1, 24):
        for j in range(1, 12):
            nominal = screen(pair, spans[i], fields[i, j], ref)
            for k, case in enumerate(fe.SETTINGS):
                rule = cases["nominal" if k < 2 else case]
                load = rule.get("load_multiplier", 1)
                cold = rule.get("cold", False)
                pitch = fe.NOMINAL[k] if k < 2 else rule["pitch_ps"]
                model = nominal
                if case in ("near", "far"):
                    ds, dz = rule["span_delta"], rule["axial_delta"]
                    x = i + ds / step
                    clipped += int(x < 0 or x > 24) * len(fe.LOADS)
                    z = translate(fields, x, j + dz, step, pair)
                    span = float(np.clip(spans[i] + ds, spans[0], spans[-1]))
                    model = screen(pair, span, z, ref, rule["scale"])
                for h, nominal_load in enumerate(fe.LOADS):
                    n, result[i - 1, j - 1, h, k] = raw.row(model, load * nominal_load, pitch, cold)
                    ticks += int(n)
    values = np.round(result, 6)
    states = np.bincount(values[..., 0].astype(int).ravel(), minlength=len(ft.STATES))
    return values, dict(
        reference_ev=ref,
        ticks=ticks,
        clipped=clipped,
        states=dict(zip(ft.STATES, states.tolist(), strict=True)),
        hash=fe.ta.array_key(values),
    )


def build(snapshot):
    spec = raw.settings()
    cases = json.loads(raw.turn_live.RECIPES.read_bytes())["cases"]
    info = json.loads(raw.source.REPORT.read_bytes())
    if snapshot.sha256 != spec["parent"] or snapshot.tables(raw.source.TABLE) != info["inputs"]:
        raise ValueError("Expected the original static data")
    legacy = raw.read()
    full = np.full_like(legacy.data, np.nan)
    metadata = {}
    for split in raw.source.bank.GEARS:
        for mesh, clock, samples in raw.scans(snapshot, split, info["cad"]):
            pair = raw.pair(mesh, info["cad"])
            key = f"{mesh}-k{clock}"
            ix = cf.PAIRS.index(mesh), slice(None), slice(None), cf.CLOCKS.index(clock)
            full[ix], metadata[key] = estimate(samples, mesh, pair, cases)
            print(key, metadata[key]["ticks"], flush=True)
    if len(metadata) != 30:
        raise ValueError("Missing or repeated orientation")
    return fe.Estimates(full), metadata


def read(path=TABLE, receipt=REPORT):
    protocol()
    d = json.loads(receipt.read_bytes())
    grid = fe.Estimates.load(path, sha256=d["sha256"])
    if (
        d["plan"] != PIN
        or d["builder"] != digest(Path(__file__))
        or d["bytes"] != path.stat().st_size
        or d["ticks"] != sum(v["ticks"] for v in d["scans"].values())
        or len(d["scans"]) != 30
    ):
        raise ValueError("Changed approximation")
    for m, mesh in enumerate(cf.PAIRS):
        for c, clock in enumerate(cf.CLOCKS):
            trial = grid.data[m, :, :, c]
            if d["scans"][f"{mesh}-k{clock}"]["hash"] != fe.ta.array_key(trial):
                raise ValueError("Different estimated runs")
    return grid


def run(a):
    protocol()
    if (
        any(p.resolve().is_relative_to(a.snapshot.resolve()) for p in (a.out, a.receipt))
        or a.out.resolve() == a.receipt.resolve()
    ):
        raise ValueError("Keep outputs separate")
    if not a.verify and (a.out.exists() or a.receipt.exists()):
        raise FileExistsError("Use fresh destinations or --verify")
    grid, scans = build(Snapshot(a.snapshot, sha256=raw.settings()["parent"]))
    if not a.verify:
        buf = io.BytesIO()
        pq.write_table(
            grid.table(),
            buf,
            compression="zstd",
            compression_level=8,
            use_dictionary=["mesh", "setting", "status"],
            row_group_size=15180,
        )
        a.out.parent.mkdir(exist_ok=True, parents=True)
        with a.out.open("xb") as fp:
            fp.write(buf.getvalue())
        atomic_json(
            a.receipt,
            dict(
                plan=PIN,
                builder=digest(Path(__file__)),
                scans=scans,
                ticks=sum(v["ticks"] for v in scans.values()),
                bytes=a.out.stat().st_size,
                sha256=digest(a.out),
            ),
        )
    if (
        not np.array_equal(read(a.out, a.receipt).data, grid.data)
        or json.loads(a.receipt.read_bytes())["scans"] != scans
    ):
        raise ValueError("Different computed values")
    print(digest(a.out), a.out.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=raw.source.ROOT)
    p.add_argument("--out", type=Path, default=TABLE)
    p.add_argument("--receipt", type=Path, default=REPORT)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
