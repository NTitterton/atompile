"""Separate position sensitivity from strength sensitivity on a balanced grid."""

from __future__ import annotations

from statistics import fmean

import numpy as np

from . import single_choices as q

task, api = q.task, q.api
RULES = "d6e87f529fc7b6b763d5ed71de77189bb84416fc07cbf064e0def299ddafd176"
SITES = 157
PPM = (0, 15, 63, 255, 1023, 2047, 8191, 32767)
LEVELS = tuple(map(api.magnitude, PPM))
PRIMARY = tuple(f"guided-league-{s}" for s in q.t.SEEDS)


def questions(rows):
    labels = task.catalog(rows).labels
    old = [word for word in labels if word.startswith(" +6")]
    sites = sorted({s[:-4] for s in old})
    if len(rows) != 440 or len(old) != 1176 or len(sites) != SITES or len(labels) != 4109:
        raise ValueError("Changed fill positions")
    tags = tuple(f"{site}{k:03d}?" for site in sites for k in LEVELS)
    return task.Catalog(tags, np.empty((0, task.WIDTH), dtype=np.int64)), len(
        set(tags).intersection(old)
    )


def preference(d):
    pos = int(np.count_nonzero(d > 0))
    neg = int(np.count_nonzero(d < 0))
    return dict(stronger=pos, weaker=neg, indifferent=int(d.size - pos - neg), pairs=int(d.size))


def table(matrix):
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != len(LEVELS) or a.shape[0] < 2 or not np.isfinite(a).all():
        raise ValueError("Need complete site rows")
    n = len(a)
    low, high = PPM.index(255), PPM.index(8191)
    gap = a[:, high, None] - a[None, :, low]
    stronger = np.diff(a, axis=1)
    avg = float(a.mean())
    # Center once before taking marginal means. The grid gives equal weight to every site and level.
    d = a - avg
    site = d.mean(axis=1, keepdims=True)
    level = d.mean(axis=0, keepdims=True)
    interaction = d - site - level
    if np.ptp(a) == 0:
        total = 0.0
        shares = [0.0] * 3
    else:
        total = float(np.mean(d * d))
        shares = [float(np.mean(v * v) / total) for v in (site, level, interaction)]
        if not np.isfinite(total) or abs(sum(shares) - 1) > 1e-10:
            raise ValueError("Nonorthogonal effects")
    return dict(
        mean=avg,
        variance=total,
        site=shares[0],
        strength=shares[1],
        interaction=shares[2],
        difference=shares[0] - shares[1],
        means=a.mean(axis=0).tolist(),
        same_site=preference(np.diag(gap)),
        different_site=preference(gap[~np.eye(n, dtype=bool)]),
        adjacent=preference(stronger),
        extremes=preference(a[:, -1] - a[:, 0]),
        increasing=int((stronger > 0).all(axis=1).sum()),
    )


def evaluate(panel, raw):
    n = SITES * len(LEVELS)
    if (
        len(panel.labels) != n
        or len(set(panel.labels)) != n
        or any(
            not name.startswith(" +6")
            or not name.endswith(f"{LEVELS[i % 8]:03d}?")
            or name[:-4] != panel.labels[i // 8 * 8][:-4]
            for i, name in enumerate(panel.labels)
        )
    ):
        raise ValueError("Expected a full, position-major inventory")
    data = q.decode(raw, n)
    scores, _ = q.policies(panel, data)
    delta = {key: task.centered(data[key], data["base"]) for key in q.ROLES if key in scores}

    def scan(results):
        return {name: table(x.reshape(SITES, len(LEVELS))) for name, x in results.items()}

    total = scan(scores)
    prior = total["prior"]
    if (
        abs(prior["strength"] - 1) > 1e-10
        or prior["different_site"]["weaker"]
        or prior["increasing"] != SITES
    ):
        raise ValueError("Physical prior lost ordering")
    return dict(
        primary=fmean(total[k]["difference"] for k in PRIMARY),
        prompts=n,
        readouts=n * sum(q.READS.values()),
        scores=total,
        adaptation=scan(delta),
    )
