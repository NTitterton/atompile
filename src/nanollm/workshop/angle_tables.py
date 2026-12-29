"""Interleave stationary torque samples without moving the original test angles."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import pattern_sweeps as s

a, c, f, game = s.a, s.c, s.f, s.game
t, p = f.t, f.p
SPEC = Path("configs/angle-transfer.json")
PIN = "7336682477c5f16619b58d4281101544939d08af009db6831bb02c02857798a9"
PLAN = Path("reports/angle-transfer-plan.json")
TABLES = Path("reports/angle-tables.json")
ROOT = Path("runs/angle-tables")
PHASES = (0, 1, 2, 3, 5, 6, 7)
SITES = 32
JOBS = tuple((k, site) for k in PHASES for site in range(SITES))


@lru_cache(maxsize=1)
def settings():
    cfg = s.verify_file(SPEC, PIN)
    if (
        any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["files"].items())
        or tuple(cfg["new_phases"]) != PHASES
        or cfg["original"] != 4
        or game.PHASE["test"] != 1
        or cfg["angle_denominator"] != 128
        or cfg["angles_per_phase"] != c.ANGLES
        or cfg["sites"] != game.SIZE["test"]
        or cfg["sites"] != SITES
        or len(t.lag_grid()) != cfg["lag_samples"]
        or cfg["requests"] != len(game.requests("test"))
    ):
        raise ValueError("Changed angle experiment")
    return cfg


def bounds():
    """Continuous radius bound for any lag. Ignore axial separation and driver orientation."""
    common, bands = t.split_mesh(p.partition())
    a, b = common.driver, common.follower
    if not np.isclose(a.period * 8, 2 * np.pi) or not np.isclose(b.period * 16, 2 * np.pi):
        raise ValueError("Unknown period")
    # Every registration is a shift by an integer input pitch. Cover all eight angular phases together.
    span = (
        min(game.placement(part, s)[0] for part in game.PARTS for s in range(game.SIZE[part]))
        / 1000
    )
    pts = np.array([[q.follower.atoms.xyz[:, :2] for q in choices] for choices in bands])
    z = pts[..., 0] + 1j * pts[..., 1]
    limit = a.radius + 10.2 + 1e-8
    if (
        span - 32 <= limit
        or abs(z).max() >= span
        or abs(z).min() <= 0
        or pts.shape != (16, 4, 12, 2)
    ):
        raise ValueError("Core or patches outside the envelope")
    total = Counter()
    for i in range(2048):
        angle = common.poses(i / 128, 0.0, span, 0.0)[1]
        # The closest approach occurs at the axis-facing angle, clipped to the allowed lag interval.
        theta = np.maximum(
            abs(np.angle(-np.exp(1j * (np.angle(z) + angle)))) - t.settings()["lag_max"] * b.period,
            0.0,
        )
        radius_sq = (span - abs(z)) ** 2 + 2 * span * abs(z) * (1 - np.cos(theta))
        sites = np.flatnonzero((radius_sq <= limit**2).any(axis=(1, 2)))
        width = min(max([(int(j) - k) % 16 + 1 for j in sites], default=0) for k in range(16))
        if width > 4:
            raise ValueError("Patch neighborhood exceeds four consecutive teeth")
        total[str(width)] += 1
    return dict(span_A=span, core_lower_A=span - a.radius - 32, cutoff_A=10.2, widths=dict(total))


def angle(phase, j):
    game.integer(phase, 8)
    game.integer(j, c.ANGLES)
    return (8 * j + phase) / 128


def plan():
    cfg = settings()
    f.check()
    reference = a.restore(s.LEDGER)
    loc = [game.placement("test", i) for i in range(SITES)]
    headings = sorted(angle(phase, j) for phase in range(8) for j in range(256))
    if headings != [j / 128 for j in range(2048)] or any(
        angle(4, j) != (2 * j + v[3]) / 32 for v in loc for j in range(c.ANGLES)
    ):
        raise ValueError("Missing positions or changed phase")
    return dict(
        version="angle-transfer-plan-1",
        rules=PIN,
        code=digest(Path(__file__)),
        sources={**f.source(), "original": digest(Path(s.__file__))},
        grid=cfg["files"][str(f.REPORTS["test"])],
        questions=a.stamp(reference["tasks"]["test"]),
        locations=list(map(list, loc)),
        loads=list(c.torques("test")),
        bound=bounds(),
        jobs=list(map(list, JOBS)),
    )


def sealed(pin):
    old = s.verify_file(PLAN, pin)
    if old != plan():
        raise ValueError("Changed angles or physical sources")
    return old


def measure(phase, site, reverse):
    game.integer(site, SITES)
    location = game.placement("test", site)
    lags = t.lag_grid()
    period = f.meshes()[0].follower.period
    torques = c.torques("test")
    indices = range(c.ANGLES)
    raw = {}
    for j in reversed(indices) if reverse else indices:
        patches, y = f.field(location, angle(phase, j), lags)
        raw[j] = patches, f.interpolate(lags, y, torques, period)
        del y
    return c.Panel(
        "test", tuple(raw[j][0] for j in indices), np.vstack([raw[j][1] for j in indices])
    )


def files(root, key):
    if key not in JOBS:
        raise ValueError("Phase or site outside the plan")
    phase, site = key
    name = f"{phase}.{site:02d}"
    return root / (name + ".bin"), root / (name + ".verified")


def receipt(root, key, pin):
    path, mark = files(root, key)
    doc = dict(plan=pin, phase=key[0], site=key[1], sha256=digest(path), bytes=path.stat().st_size)
    return mark, doc


def work(job):
    root, key, pin, verify, reserve = job
    a.m.f.budget(root, reserve, f.CAP * 2)
    path, mark = files(root, key)
    if path.is_symlink() or mark.is_symlink() or (verify and not path.is_file()):
        raise ValueError("Expected a real drawing table")
    panel = measure(*key, verify)
    a.scan.write_once(path, panel.pack(), verify)
    check = s.load_raw("test", path)
    if check.pack() != panel.pack():
        raise ValueError("Storage changed a reading")
    if verify:
        marker, doc = receipt(root, key, pin)
        a.scan.write_once(marker, a.WRITE(doc), False)
    return key


def sweep(args):
    verify = args.mode == "repeat"
    root = args.root
    if root.is_symlink() or (verify and not root.is_dir()):
        raise ValueError("Expected isolated storage")
    if not verify:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    a.m.f.budget(root, args.reserve_gb, f.CAP * (args.workers if verify else args.end - args.start))
    a.scan.write_once(root / "plan.sha256", args.plan.encode(), verify)
    jobs = [(root, k, args.plan, verify, args.reserve_gb) for k in JOBS[args.start : args.end]]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for i, key in enumerate(pool.map(work, jobs), 1):
            print(args.mode, i, len(jobs), *key, flush=True)


def collect(root, prior, pin):
    contract = sealed(pin)
    original = s.validate(prior, "test", contract["grid"])
    if (
        root.is_symlink()
        or not root.is_dir()
        or {p.name for p in root.iterdir()}
        != {"plan.sha256", *[q.name for k in JOBS for q in files(root, k)]}
    ):
        raise ValueError("Wrong file inventory")
    a.scan.write_once(root / "plan.sha256", pin.encode(), True)
    rows = []
    for key in JOBS:
        path, _ = files(root, key)
        panel = s.load_raw("test", path)
        marker, doc = receipt(root, key, pin)
        a.scan.write_once(marker, a.WRITE(doc), True)
        rows.append(dict(**doc, **panel.info()))
    return dict(
        version="angle-transfer-grid-1",
        plan=pin,
        source=contract["grid"],
        phases=list(PHASES),
        original_readings=original["readings"],
        readings=sum(v["readings"] for v in rows),
        bytes=sum(v["bytes"] for v in rows),
        clipped=sum(v["clipped"] for v in rows),
        failures=sum(sum(v["stops"].values()) for v in rows),
        rows=rows,
    )
