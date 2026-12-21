"""Cheap engineering baseline using only the measured supervision library."""

from __future__ import annotations

import heapq
import math
from collections import defaultdict

from .arena import N


class Nearest:
    """Estimate each complete program's utility at nearby operating windows."""

    def __init__(self, train, config):
        if train.split != "train" or config["version"] != "assembly-neighbor-control-v1":
            raise ValueError("Fit the baseline on supervision only")
        self.k = config["k"]
        self.scales = config["scales"]
        if (
            type(self.k) is not int
            or self.k < 1
            or set(self.scales) != {"span", "axial", "load", "pitch"}
            or any(not math.isfinite(v) or v <= 0 for v in self.scales.values())
        ):
            raise ValueError("Invalid neighborhood")
        self.records = defaultdict(list)
        self.values = {}
        for row in train.observations:
            self.records[self.cell(row)].append(row)
            self.values[row.request_id] = tuple(train.utility(row, i) for i in range(N))

    @staticmethod
    def cell(r):
        return ("S8-S16" if r.pair == "S16-S8" else r.pair, r.load > 0, r.support, r.goal)

    def neighbors(self, r):
        loc = {key: getattr(r, key) for key in self.scales}
        if r.pair == "S16-S8":
            loc["axial"] *= -1

        def order(s):
            return math.fsum(
                ((loc[k] - getattr(s, k)) / v) ** 2 for k, v in self.scales.items()
            ), s.request_id

        rows = self.records.get(self.cell(r), [])
        if len(rows) < self.k:
            raise ValueError("Insufficient supervision windows")
        return tuple(s.request_id for s in heapq.nsmallest(self.k, rows, key=order))

    def __call__(self, r):
        ids = self.neighbors(r)
        return max(range(N), key=lambda i: math.fsum(self.values[key][i] for key in ids))
