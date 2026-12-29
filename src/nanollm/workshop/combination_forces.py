"""Repeat new grids in private storage and publish only checksums before bidding."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import combination_controls as b

a, q, c, sweep, f = b.a, b.q, b.c, b.sweep, b.sweep.f
REPORT = Path("reports/combination-equilibria.json")
N = len(q.LOCATIONS) * 2
LIMIT = 10_000_000


@dataclass(frozen=True)
class Table:
    """The physical loads come from the new plan, independent of the binary layout."""

    sites: tuple
    ticks: np.ndarray

    def __post_init__(self):
        c.header(self.sites)
        n = sum(4 ** len(scope) for scope in self.sites)
        if self.ticks.shape != (n, len(b.signed())) or self.ticks.dtype != np.dtype("<i4"):
            raise ValueError("Invalid new force table")
        c.valid(self.ticks)
        self.ticks.flags.writeable = False

    blocks = c.Panel.blocks
    sums = c.Panel.sums
    at = c.Panel.at
    pack = c.Panel.pack

    @classmethod
    def unpack(cls, raw):
        if type(raw) is not bytes or not 512 < len(raw) <= LIMIT:
            raise ValueError("Unexpected byte count")
        masks = np.frombuffer(raw, dtype="<u2", count=256)
        sites = tuple(c.block(int(mask)) for mask in masks)
        values = np.frombuffer(raw, dtype="<i4", offset=512).reshape(-1, len(b.signed()))
        result = cls(sites, values)
        if result.pack() != raw:
            raise ValueError("Unrecognized payload")
        return result


def conditions(i):
    j, phase = divmod(q.game.integer(i, N), 2)
    return (*q.LOCATIONS[j], phase)


def measure(i):
    loc = conditions(i)
    lag = f.t.lag_grid()
    period = f.meshes()[0].follower.period
    scopes, results = [], []
    for j in range(256):
        scope, fields = f.field(loc, (2 * j + loc[3]) / 32, lag)
        scopes.append(scope)
        results.append(f.interpolate(lag, fields, b.signed(), period))
        del fields
    return Table(tuple(scopes), np.vstack(results))


def path(root, i):
    q.game.integer(i, N)
    return root / f"p{i:02d}.bin"


def read(root, i):
    p = path(root, i)
    if root.is_symlink() or p.is_symlink() or not p.is_file() or p.stat().st_size > LIMIT:
        raise ValueError("Unexpected table")
    return Table.unpack(p.read_bytes())


def inputs(plan):
    info = sweep.verify_file(b.PLAN, plan)
    known = sweep.verify_file(f.FIXED, b.settings()["lineage"]["calibration"])
    if info != b.plan() or known["source"] != f.source() or known["ledger"] != sweep.LEDGER:
        raise ValueError("Changed checks or test inputs")
    return dict(
        version="combination-grids-1",
        plan=plan,
        modules={**f.source(), **b.source(), __name__: digest(Path(__file__))},
    )


def one(spec):
    root, i, repeat, reserve = spec
    file = path(root, i)
    a.m.f.budget(root, reserve, LIMIT)
    if repeat or not file.exists():
        raw = measure(i).pack()
        if len(raw) > LIMIT:
            raise ValueError("Too many measurements")
        a.scan.write_once(file, raw, repeat)
    read(root, i)
    return dict(index=i, sha256=digest(file), size=file.stat().st_size)


def run(root, plan, n, reserve, repeat):
    if root.is_symlink() or type(n) is not int or not 1 <= n <= 12:
        raise ValueError("Use a private run directory and 1 to 12 workers")
    spec = inputs(plan)
    if not repeat:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    a.m.f.budget(root, reserve, (n if repeat else N) * LIMIT)
    a.scan.write_once(root / "source.json", a.WRITE(spec), repeat)
    jobs = [(root, i, repeat, reserve) for i in range(N)]
    if repeat:
        jobs.reverse()
    receipt = []
    with ProcessPoolExecutor(max_workers=n) as pool:
        for row in pool.map(one, jobs):
            receipt.append(row)
            print("repeated" if repeat else "measured", len(receipt), "of", N, flush=True)
    record = dict(**spec, rows=sorted(receipt, key=lambda x: x["index"]))
    a.scan.write_once(root / "tables.json", a.WRITE(record), repeat)
    if repeat:
        sweep.record(REPORT, record, REPORT.exists())


def validate(root, plan, seal):
    ref = sweep.verify_file(REPORT, seal)
    spec = inputs(plan)
    if root.is_symlink() or set(root.iterdir()) != {
        root / "source.json",
        root / "tables.json",
        *(path(root, i) for i in range(N)),
    }:
        raise ValueError("Unexpected private files")
    a.scan.write_once(root / "source.json", a.WRITE(spec), True)
    a.scan.write_once(root / "tables.json", a.WRITE(ref), True)
    rows = []
    for i in range(N):
        read(root, i)
        p = path(root, i)
        rows.append(dict(index=i, sha256=digest(p), size=p.stat().st_size))
    if ref != dict(**spec, rows=rows):
        raise ValueError("Changed table or order")


def measured(root, site):
    return read(root, 2 * site), read(root, 2 * site + 1)


def rotation(tables, word):
    """Interleave the two half-step phases before selecting loads."""
    if len(tables) != 2:
        raise ValueError("Missing half of rotation")
    return np.stack([t.at(word) for t in tables], 1).reshape(512, -1)


def windows(tables):
    if len(tables) != 2:
        raise ValueError("Need both phases")
    return c.windows(tables[0].sums()) + c.windows(tables[1].sums())


def direct(tables, draft):
    checks = []
    for k in range(4):
        word = str(k) + draft[1:]
        recorded = rotation(tables, word)
        fresh = np.stack([f.direct(conditions(i), word, b.signed()) for i in range(2)], 1).reshape(
            512, -1
        )
        checks.append(dict(word=word, **f.compare(recorded, fresh)))
    return checks


def observations(tables, draft):
    """Obtain only 49 whole words. Match each selected row to the independent window sum."""
    options = q.changes(q.digits(draft))
    lookup = {}
    for word in map(q.encode, options):
        if word not in lookup:
            lookup[word] = c.square(rotation(tables, word)).sum(0)
    if len(lookup) != 49:
        raise ValueError("Unexpected menu size")
    tensor = np.stack([lookup[q.encode(seq)] for seq in options]).reshape(16, 4, len(b.signed()))
    terms = windows(tables)
    out = []
    for j in range(q.BANDS):
        costs = tensor[:, :, 2 * j : 2 * j + 8].copy()
        probe = q.Feedback(draft, 2, costs)
        if probe.pack() != q.Feedback.measure(draft, c.band(terms, j), 2).pack():
            raise ValueError("Different measured probe scores")
        out.append(probe)
    return out


def reveal(root, training, plan, seal, models, repeat):
    validate(root, plan, seal)
    targets = b.teacher()
    panels = b.training_panels(training)
    questions = b.plan()["tests"]
    probes, controls = [], []
    reference = None
    for i in range(len(q.LOCATIONS)):
        site = questions[q.BANDS * i : (i + 1) * q.BANDS]
        tables = measured(root, i)
        draft = site[0]["draft"]
        if i == 0:
            reference = direct(tables, draft)
        for task, probe in zip(site, observations(tables, draft), strict=True):
            if task["draft"] != draft:
                raise ValueError("Different draft")
            anchor = b.neighbor(panels, targets, task["neighbor"])
            controls.append(q.menu(probe, *anchor, b.t.excluded(), repeat))
            probes.append(probe)
        print("checked" if repeat else "assembled", i + 1, "of", len(q.LOCATIONS), flush=True)
    return dict(
        plan=plan,
        tables=seal,
        source=b.source(),
        frozen=models,
        raw=b.seal([p.pack() for p in probes], b.PROBES, repeat),
        prompts=b.stamps(probes, "test"),
        direct=reference,
        controls=controls,
    )


def models(locks):
    if not locks or len(locks) != 2:
        raise ValueError("Specify fitted files in physical, ranked order")
    known = {}
    for key, pin in zip(q.ORDERS, locks, strict=True):
        model = sweep.verify_file(Path(f"reports/combination-fit-{key}.json"), pin)
        if (
            model["version"] != "combination-fit-1"
            or model["order"] != key
            or model["study"] != b.PIN
            or model["feedback"] != digest(b.REPORT)
            or model["rows"] != 1024
            or sum(x["steps"] for x in model["checks"].values()) != 3072
            or model["teacher"] != b.settings()["lineage"]["targets"]
        ):
            raise ValueError("Missing or incompatible fitted policy")
        known[key] = pin
    return known
