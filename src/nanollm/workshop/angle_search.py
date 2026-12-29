"""Repeated stationary searches on nested grids. No measurements at odd validation indices."""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from atompile import angular_resolution as q
from atompile.fetch import digest

from . import pattern_sweeps as s

a, f, game = s.a, s.f, s.game
t, p, scan = a.t, a.p, a.scan
PLAN = Path("configs/angular-resolution.json")
SPEC = "2e05a5360f138cd68b287883a97eb0b33d2da9b63875ce69b78ae3816859cc1c"
LIBRARY = Path("reports/angle-library.json")
RAW = Path("reports/angle-library.json.gz")
PICKS = Path("reports/angle-designs.json")
ROOT = Path("runs/angular-resolution")
LIMIT = 20_000_000
PER_BLOCK = 32


@lru_cache(maxsize=1)
def config():
    doc = s.verify_file(PLAN, SPEC)
    if (
        doc["mixed"] != scan.PICK
        or doc["inventory"] != s.LEDGER
        or doc["per_pitch"] != list(q.PER_PITCH)
        or doc["periods"] != list(q.ring.PERIODS)
        or doc["lag_samples"] != len(t.lag_grid(True))
        or doc["lag_samples"] != q.LAGS
        or doc["torques_pN_nm"] + doc["transfer_pN_nm"] != list(q.LEVELS)
        or tuple(t.torque(sign) for sign in t.SIGNS) != q.LEVELS[:2]
        or doc["phase_denominator"] != q.INTERVALS
        or doc["driver_pitches"] != 16
        or doc["bisections"] != scan.BISECTIONS
        or f.check()["register"] != game.PILOT[2]
        or t.settings()["span_A"] * 1000 != game.PILOT[0]
        or t.settings()["axial_A"] * 1000 != game.PILOT[1]
    ):
        raise ValueError("Inconsistent angular search protocol")
    earlier = s.verify_file(p.PICKS, doc["mixed"])
    later = s.verify_file(scan.REPORT, doc["earlier_check"])
    if (earlier["best"]["1"]["name"], earlier["best"]["16"]["name"]) != tuple(
        game.NOMINAL.values()
    ) or later["patterns"] != scan.PICK:
        raise ValueError("Changed earlier reference comparison")
    return doc


def blocked():
    return game.balance(a.restore(config()["inventory"])["drift_ids"])


def header():
    return dict(
        version="angle-search-1",
        plan=SPEC,
        prior=config()["earlier_check"],
        ledger=s.LEDGER,
        kernel=digest(t.parts.LIBRARY),
        sources={
            **t.sources(),
            **a.modules(f, p, scan, q, game, q.cost, s, a),
            __name__: digest(Path(__file__)),
        },
    )


def point(idx, repeat):
    game.integer(idx, q.SIZE)
    lags = t.lag_grid(True)
    scope, fields = f.field(game.PILOT, idx / q.FINE, lags)
    period = f.meshes()[0].follower.period
    if repeat:
        # The older solver brackets and interpolates one load at a time.
        ticks = [[v.entry() for v in t.interpolate(lags, fields, k, period)] for k in t.SIGNS]
    else:
        raw = f.interpolate(lags, fields, q.LEVELS[:2], period)
        ticks = [
            [v if v >= -q.cost.MAX else game.STOPS[v - q.cost.MIN] for v in col]
            for col in raw.T.tolist()
        ]
    result = dict(index=idx, teeth=list(scope), ticks=ticks)
    q.factor(result, idx)
    return result


def part(root, k):
    return root / f"{k:03d}.json"


def block(job):
    root, k, repeat, reserve = job
    dest = part(root, k)
    if repeat and not dest.is_file():
        raise ValueError("Missing first pass")
    a.m.f.budget(root, reserve, 1_000_000)
    ids = list(range(k * PER_BLOCK, (k + 1) * PER_BLOCK))
    records = [point(i, repeat) for i in (ids[::-1] if repeat else ids)]
    if repeat:
        records.reverse()
    scan.write_once(dest, a.WRITE(records), repeat)
    return digest(dest)


def measure(root, workers, repeat, reserve):
    if (
        type(workers) is not int
        or not 1 <= workers <= 16
        or root.is_symlink()
        or q.SIZE % PER_BLOCK
    ):
        raise ValueError("Unexpected block, worker count or directory")
    if not repeat:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    meta = header()
    blocked()
    a.m.f.budget(root, reserve, 2 * LIMIT)
    scan.write_once(root / "inputs.json", a.WRITE(meta), repeat)
    tasks = [(root, k, repeat, reserve) for k in range(q.SIZE // PER_BLOCK)]
    value = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for h in pool.map(block, tasks):
            value.append(h)
            if len(value) % 4 == 0:
                print(
                    "repeated" if repeat else "measured",
                    len(value) * PER_BLOCK,
                    "of",
                    q.SIZE,
                    flush=True,
                )
    scan.write_once(root / "first.json", a.WRITE(value), repeat)
    if repeat:
        scan.write_once(root / "repeat.json", a.WRITE(value), False)


def collect(root):
    if root.is_symlink():
        raise ValueError("Expected real survey directory")
    scan.write_once(root / "inputs.json", a.WRITE(header()), True)
    data = []
    hashes = []
    for i in range(q.SIZE // PER_BLOCK):
        path = part(root, i)
        if path.is_symlink() or path.stat().st_size > 1_000_000:
            raise ValueError("Invalid survey block")
        entries = json.loads(path.read_bytes())
        if len(entries) != PER_BLOCK:
            raise ValueError("Wrong number of readings")
        data.extend(entries)
        hashes.append(digest(path))
    for key in ("first", "repeat"):
        scan.write_once(root / (key + ".json"), a.WRITE(hashes), True)
    return data


def decode(path, limit=LIMIT):
    if path.is_symlink() or path.stat().st_size > limit:
        raise ValueError("Oversized or redirected report")
    with gzip.open(path, "rb") as r:
        raw = r.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Too much data")
    data = json.loads(raw)
    if a.WRITE(data) != raw:
        raise ValueError("Noncanonical archive")
    return data


def write(data, path, verify, reserve, limit=LIMIT):
    body = a.WRITE(data)
    if len(body) > limit or path.is_symlink():
        raise ValueError("Invalid data or report path")
    a.m.f.budget(path.parent, reserve, limit + 2_000_000)
    if not verify and not path.exists():
        scan.write_once(path, gzip.compress(body, mtime=0), False)
    if decode(path, limit) != data:
        raise ValueError("Raw data changed")
    return dict(sha256=digest(path), payload=a.stamp(data))


def summarize(rows, info):
    return dict(**header(), **info, **q.inventory(rows))


def export(root, verify, reserve):
    rows = collect(root)
    info = write(rows, RAW, verify, reserve)
    s.record(LIBRARY, summarize(rows, info), verify)


def tables(pin):
    note = s.verify_file(LIBRARY, pin)
    rows = decode(RAW)
    if summarize(rows, dict(sha256=digest(RAW), payload=a.stamp(rows))) != note:
        raise ValueError("Different angular library")
    return rows


def search(rows, exclusions, reverse):
    factors = q.matrices(rows)
    best = {}
    for k in q.PER_PITCH:
        panel = q.subset(factors, k)
        chosen = q.resolved(panel, exclusions, reverse)
        # Exhaust all four shorter repeat families independently of elimination.
        compact = q.compress(panel)

        def accept(word):
            return game.read(word) not in exclusions

        for b in q.ring.PERIODS[:-1]:
            target = chosen[str(b)]
            if p.exhaustive(compact, b, accept) != (
                target["misses"],
                target["squared_ticks"],
                game.read(target["word"]),
            ):
                raise ValueError("Short-repeat disagreement")
        best[str(k)] = chosen
    return best


def select(pin, reverse):
    data = tables(pin)
    best = search(data, blocked(), reverse)
    assigned = q.assignments(best)
    drawings = {}
    for word in sorted(set(assigned.values())):
        mesh, desc = p.assembly(word)
        if not p.eligible(word) or desc["mass_mDa"] != a.m.MASS or mesh.ratio != 0.5:
            raise ValueError("Invalid submission")
        drawings[word] = desc
    return dict(
        version="angle-designs-1",
        spec=SPEC,
        library=pin,
        search=best,
        roles=assigned,
        drawings=drawings,
        source=header()["sources"],
    )


def picks(pin):
    report = s.verify_file(PICKS, pin)
    if (
        report["spec"] != SPEC
        or report["library"] != digest(LIBRARY)
        or report["source"] != header()["sources"]
        or report["roles"] != q.assignments(report["search"])
        or set(report["drawings"]) != set(report["roles"].values())
    ):
        raise ValueError("Different angular submissions")
    return report
