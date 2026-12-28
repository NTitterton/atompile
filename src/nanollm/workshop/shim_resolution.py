"""Paired timestep diagnostic for training outcomes. Never read by the optimizers."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import shim_game
from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game, league

from . import cache, shims
from . import shim_fit as fit
from . import shim_match as match

CONFIG = game.ROOT / "configs/shim-resolution.json"
PIN = "15f366a7b5f494e04d9483dd991532a973f7f1238138a0ab7eb5ffb3c0c8bad0"
REPORT = Path("reports/shim-resolution.json")
PANEL = "resolution"


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different timestep diagnostic")
    doc = json.loads(CONFIG.read_bytes())
    if doc["shims"] != shims.PIN or doc["selection"] != shims.settings()["selection"]:
        raise ValueError("Changed training study")
    return doc


def indices():
    cfg = settings()["sample"]
    return range(cfg["first"], cfg["first"] + cfg["count"])


def schedule():
    cfg = settings()["sample"]
    sites = [shims.sites()["train"][i] for i in indices()]
    spec = {k: cfg[k] for k in ("pitches", "dt")}
    if spec != shims.mode("test") or cfg["stage"] != PANEL or cfg["source"] != "train":
        raise ValueError("Mismatched timestep or conditions")
    return dict(
        protocol=PIN,
        module=digest(Path(__file__)),
        training=fingerprint(shims.schedule("train")),
        sites=fingerprint([s.vector for s in sites]),
        count=len(sites),
        mode=spec,
        launches=sum(len(set(shims.choices(s))) for s in sites) * 8,
    )


def value(b):
    """Optimal simultaneous strategies only in hindsight."""
    if b.all(axis=1).any():
        return 1.0
    if not b.any(axis=0).all():
        return 0.0
    row = dict(passed=b.tolist(), score=(b.mean(1) / 2).tolist())
    return round(shim_game.equilibrium(row)[2], 10)


def summary(coarse, fine, distinct):
    a, b = fit.verdicts(coarse), fit.verdicts(fine)
    if (
        a.shape != b.shape
        or distinct.shape != a.shape[:2]
        or distinct.dtype != bool
        or not distinct.any(1).all()
    ):
        raise ValueError("Unmatched coarse and fine samples")
    n = len(a)
    cfg = settings()["bootstrap"]
    samples = np.random.default_rng(cfg["seed"]).integers(0, n, (cfg["draws"], n))

    def estimate(x):
        return match.interval(x, samples)

    def compare(x, y):
        # Installations are the resampling unit, even for individual starts.
        diff = y.astype(float) - x.astype(float)
        return dict(
            total=x.size,
            before=int(x.sum()),
            after=int(y.sum()),
            lost=int((diff < 0).sum()),
            gained=int((diff > 0).sum()),
            changes=int((diff != 0).sum()),
            rate=estimate(np.abs(diff).reshape(n, -1).mean(1)),
            gain=estimate(diff.reshape(n, -1).mean(1)),
            physical_changes=int(np.count_nonzero(diff[distinct])),
            physical=int(x[distinct].size),
        )

    speed = compare(a[:, :, :4], b[:, :, :4])
    torque = compare(a[:, :, 4:], b[:, :, 4:])
    by_case = {}
    for j in range(8):
        k = shim_game.STARTS[j // 4] + "_" + shim_game.CASES[j % 4]
        by_case[k] = compare(a[:, :, j], b[:, :, j])
    complete = compare(a.min(2), b.min(2))
    old, new = match.score_matrix(a), match.score_matrix(b)
    left, right = old == old.max(1, keepdims=True), new == new.max(1, keepdims=True)
    surviving = (left & right).sum(1)
    regret = new.max(1) - (new * left).sum(1) / left.sum(1)
    before, after = np.array(list(map(value, a))), np.array(list(map(value, b)))

    def letters(rows):
        return np.array([[t["work"] for t in group] for group in rows], float)

    work1, work2 = map(letters, (coarse, fine))
    by_letter = {
        code: dict(
            coarse=float(old[:, j].mean()),
            fine=float(new[:, j].mean()),
            change=estimate(new[:, j] - old[:, j]),
            work_coarse=float(work1[:, j].mean()),
            work_fine=float(work2[:, j].mean()),
            work_change=estimate(work2[:, j] - work1[:, j]),
        )
        for j, code in enumerate(shims.CODES)
    }
    return dict(
        primary=torque["rate"],
        count=n,
        speed=speed,
        torque=torque,
        complete=complete,
        by_case=by_case,
        by_letter=by_letter,
        rankings=dict(
            set_changed=int((left != right).any(1).sum()),
            no_overlap=int((surviving == 0).sum()),
            coarse_ties=int((left.sum(1) > 1).sum()),
            fine_ties=int((right.sum(1) > 1).sum()),
            best_retained=estimate(surviving / left.sum(1)),
            fine_max=float(new.max(1).mean()),
            regret=estimate(regret),
        ),
        guaranteed=dict(
            coarse=float(before.mean()),
            fine=float(after.mean()),
            change=estimate(after - before),
            before_positive=int((before > 0).sum()),
            after_positive=int((after > 0).sum()),
            lost=int(((before > 0) & (after == 0)).sum()),
            gained=int(((before == 0) & (after > 0)).sum()),
        ),
    )


def run(root, *, pool=None, reserve=10, emit=None):
    plan = schedule()
    key = fingerprint(plan)
    spec = plan["mode"]
    fine, coarse, hashes, original, distinct = [], [], [], [], []
    steps = launches = 0
    folder = Path(root) / PANEL
    host = shims.study.identity() if pool is not None else None
    with league.lock(folder, verify=pool is None):
        for i in indices():
            site = shims.sites()["train"][i]
            name = f"site-{i:04d}.json.gz"
            # Coarse files become visible by atomic rename. Never edit the training receipts.
            src = Path(root) / "train" / name
            prior = league.restore(src)
            if prior["request"] != dict(plan=plan["training"], seal=None, site=i):
                raise ValueError("Different coarse input")
            before = shims.read_site(site, shims.mode("train"), prior["data"])
            coarse.append(before)
            original.append(digest(src))
            req = dict(site=i, plan=key, prior=original[-1])
            builds = shims.choices(site)
            distinct.append([builds.index(b) == j for j, b in enumerate(builds)])
            path = folder / name
            new = not path.exists()
            if new:
                if pool is None:
                    raise ValueError("Missing resolution measurements")
                cache.budget(folder, reserve, 8_000_000)
                record = dict(
                    host=host,
                    request=req,
                    data=shims.study.measure(pool, list(dict.fromkeys(builds)), site, spec),
                )
            else:
                record = league.restore(path)
                if host is None:
                    host = record["host"]
                    shims.study.compatible(host)
            if (
                set(record) != {"host", "request", "data"}
                or record["request"] != req
                or record["host"] != host
                or prior["host"] != host
            ):
                raise ValueError("Mismatched numerical builds or schedule")
            pair = record["data"]
            fine.append(shims.read_site(site, spec, pair))
            if new:
                league.store(path, record)
            hashes.append(digest(path))
            steps += sum(r["steps"] for item in pair for runs in item.values() for r in runs)
            launches += 8 * len(pair)
            if emit is not None:
                emit(PANEL, i, site, pair)
            if new:
                print(
                    PANEL,
                    len(fine),
                    "of",
                    plan["count"],
                    "training site",
                    i,
                    "steps",
                    steps,
                    flush=True,
                )
        if (
            launches != plan["launches"]
            or len(list(folder.glob("site-*.json.gz"))) != plan["count"]
        ):
            raise ValueError("Wrong number of paired records")
    report = dict(
        protocol=PIN,
        plan=plan,
        host=host,
        steps=steps,
        coarse=fingerprint(original),
        fine=fingerprint(hashes),
        games=fingerprint(fine),
        reader=digest(Path(shim_game.__file__)),
        **summary(coarse, fine, np.asarray(distinct)),
    )
    return report, fine
