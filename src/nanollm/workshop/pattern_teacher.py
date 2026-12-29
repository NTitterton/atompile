"""Use training tables only. Recompute mean-cost optima in both directions around the ring."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import pattern_teacher as teacher

from . import pattern_sweeps as sweeps

a, c, game = sweeps.a, sweeps.c, sweeps.game
REPORT = Path("reports/pattern-teacher.json")


@lru_cache(maxsize=1)
def excluded():
    return game.balance(a.restore(sweeps.LEDGER)["drift_ids"])


def panel(root, i):
    return sweeps.load_raw("train", sweeps.file(root / "train", i))


def choose(request):
    root, i, reverse = request
    return teacher.solve(panel(root, i), excluded(), reverse)


def train_game(root, workers, reverse):
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("Invalid process count")
    groups = {str(k): [] for k in game.REGISTERS}
    labels = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(root, i, reverse) for i in range(game.SIZE["train"])]
        for i, (values, table) in enumerate(pool.map(choose, jobs)):
            key = game.placement("train", i)[2]
            groups[str(key)].append(table)
            labels.extend(values)
            if (i + 1) % 8 == 0:
                print("Solved", i + 1, "sites", flush=True)
    total = {
        k: c.optimum(c.merged(terms), excluded(), reverse=reverse) for k, terms in groups.items()
    }
    return teacher.summarize(labels, total)


def preparation(pin):
    return dict(
        version="pattern-teacher-1",
        spec=a.PIN,
        ledger=sweeps.LEDGER,
        training=pin,
        sources={**a.modules(teacher, c, game, sweeps), "script": a.digest(Path(__file__))},
    )


def build(root, pin, workers, reverse):
    sweeps.validate(root, "train", pin)
    report = dict(**preparation(pin), solutions=train_game(root, workers, reverse))
    report["controls"] = teacher.controls(report)
    return report


def check_targets(data):
    blocked = excluded()
    rows = data["solutions"]["targets"]
    controls = teacher.controls(data)
    if data["controls"] != controls or len(rows) != 1024:
        raise ValueError("Wrong training controls")
    for row in rows + list(data["solutions"]["register"].values()):
        if (
            game.read(row["word"]) in blocked
            or type(row["cost"]) is not int
            or row["cost"] < 0
            or type(row["skipped"]) is not int
            or not 0 <= row["skipped"] <= len(blocked)
        ):
            raise ValueError("Invalid training solution")
    return rows


def restore(pin):
    data = sweeps.verify_file(REPORT, pin)
    if any(data[k] != v for k, v in preparation(sweeps.digest(sweeps.f.REPORTS["train"])).items()):
        raise ValueError("Different training source")
    check_targets(data)
    return data


def rewards(root, pin):
    """Return unscaled, exact window losses for a fixed training ledger."""
    data = restore(pin)
    sweeps.validate(root, "train", data["training"])
    rows = data["solutions"]["targets"]
    actions = np.array([c.ring.digits(game.read(x["word"])) for x in rows])
    raw = np.empty((len(rows), 8, 16, 256), dtype=np.int64)
    pos = 0
    for i in range(game.SIZE["train"]):
        table = panel(root, i)
        window = c.windows(table.sums())
        for j in range(game.BANDS["train"]):
            raw[pos] = c.band(window, j)
            picked = rows[pos]
            observed = raw[pos, :, np.arange(16), c.selected(picked["word"])]
            direct = c.at_band(table, picked["word"], j, excluded())
            if (
                observed.sum(0).tolist() != direct["cost"]
                or int(observed.sum()) != picked["cost"]
                or sum(direct["missed"]) != picked["missed"]
                or sum(direct["clipped"]) != picked["clipped"]
            ):
                raise ValueError("Different equilibrium cost")
            pos += 1
    return actions, raw
