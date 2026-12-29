"""Count which of H16's six unedited spoke sections still reach the hub.

The diagnostic removes the rim from a carbon graph in memory. Every actual
drawing still has its rim. This is neither a torque test nor a bond order.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from . import body_cuts as c


class Routes:
    def __init__(self):
        _, body = c.stock()
        self.body = body
        self.inside = (body.z == 6) & (body.r <= 36.0)
        self.hub = (body.z == 6) & (body.r <= 10.0)
        shell = self.inside & (body.r >= 32.0)
        ids = np.flatnonzero(shell)
        components = self.components(shell)
        if len(ids) != 6 * 24 or set(np.bincount(components)) != {24}:
            raise ValueError("Expected six 24-carbon sections")
        xy = body.xyz[ids, :2]
        raw = np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360
        positions = {}
        for label in range(6):
            block = components == label
            slot = (raw[block] // 60).astype(int)
            if not (slot == slot[0]).all():
                raise ValueError("Unexpected spoke positions")
            positions[30 + 60 * int(slot[0])] = ids[block]
        if len(positions) != 6:
            raise ValueError("Overlapping sections")
        self.sections = dict(sorted(positions.items()))

    def components(self, mask):
        count = int(mask.sum())
        points = np.cumsum(mask) - 1
        a, b = self.body.u, self.body.v
        keep = mask[a] & mask[b]
        graph = sparse.csr_matrix(
            (np.ones(keep.sum(), np.int8), (points[a[keep]], points[b[keep]])), shape=(count, count)
        )
        return sparse.csgraph.connected_components(graph, directed=False)[1]

    def direct(self, removed):
        """Return sector midpoints in degrees, measured counterclockwise from +x."""
        body = self.body
        ids = np.asarray(removed)
        if ids.ndim != 1 or (
            len(ids) > 0
            and (
                ids.dtype.kind not in "iu"
                or ids.min() < 0
                or ids.max() >= len(body.z)
                or not np.all(ids[1:] > ids[:-1])
                or not np.all(body.allowed[ids])
            )
        ):
            raise ValueError("Expected sorted original editable carbon indices")
        region = self.inside.copy()
        if len(ids):
            region[ids] = False
        groups = np.full(len(region), -1, int)
        groups[region] = self.components(region)
        hub = np.unique(groups[self.hub])
        if len(hub) != 1:
            raise ValueError("Disconnected inner region")
        direct = []
        for label, sites in self.sections.items():
            if not np.all(groups[sites] == groups[sites[0]]):
                raise ValueError("Broken section")
            if groups[sites[0]] == hub[0]:
                direct.append(label)
        return direct


def accepted(rows):
    """Walk each parent chain once, keeping the deletion IDs for accepted edits."""
    cuts = {-1: set()}
    for i, row in enumerate(rows):
        if i != row["id"] or row["parent"] not in cuts:
            raise ValueError("Invalid lineage")
        if row["result"] not in {"eligible", "intermediate"}:
            continue
        source = cuts[row["parent"]]
        delta = row["new"]
        if not delta or source.intersection(delta) or delta != sorted(set(delta)):
            raise ValueError("Invalid step")
        full = source.union(delta)
        ids = np.asarray(sorted(full), int)
        if c.stamp(ids) != row["carbon_sha256"]:
            raise ValueError("Changed carbon deletion set")
        if row["result"] == "intermediate":
            cuts[i] = full
        yield row, ids
