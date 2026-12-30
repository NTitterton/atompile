"""Use Fixed Rim. Toggle the five selected edits and score one gear at many loads.

Costs are sums of squared error ticks, in physical load order. The independent
angle panels can be downloaded one installation at a time. The scoring path
only needs the smaller cost table. The test cases have already been disclosed.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

from . import fixed_rim as rule
from . import guide, tables, tooth_interactions
from . import pattern_tables as archive
from .snapshot import Snapshot

g, c = rule.g, rule.c
ROOT = tables.DEFAULT / "fixed-rim"
POSITIONS = (0, 11, 12, 13, 15)
WORDS = tuple(
    "".join("3" if j in POSITIONS and mask >> POSITIONS.index(j) & 1 else "0" for j in range(16))
    for mask in range(32)
)
OFFSETS = (
    (98, 58),
    (55, 249),
    (-19, 294),
    (-83, 166),
    (-98, -58),
    (-55, -249),
    (19, -294),
    (83, -166),
)
ANGLES = dict(train=256, test=512)
LOADS = dict(train=tuple(c.torques("train")), test=tuple(g.levels(719, 18)))
SIZES = dict(train=2048, test=2192)
COUNTS = {k: archive.COUNTS[k] for k in ("rotors", "edits", "layouts", "excluded")}
COUNTS.update(
    designs=dict(geometry=49),
    selections=dict(train=45),
    sites=dict(train=64, test=64),
    costs=SIZES,
    panels={k: ANGLES[k] * count for k, count in SIZES.items()},
)


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("fixed-rim", {}).get("manifest")
    if type(sha256) is not str or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Need a trusted Fixed Rim manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Wrong Fixed Rim table sizes")
    return db


def word(mask):
    return WORDS[g.integer(mask, 32)]


def part_size(part):
    if part not in ANGLES:
        raise ValueError("Expected train or test")
    return ANGLES[part]


def installation(part, site):
    """Return shaft spacing and axial offset in milliångströms plus register."""
    part_size(part)
    k, register = divmod(g.integer(site, 64), 8)
    if part == "train":
        return g.placement("train", site)[:3]
    dx, dy = OFFSETS[k]
    return 81500 + dx, -5750 + dy, register


def turn64(part, j):
    """Shaft motion in sixty-fourths of a tooth pitch."""
    i = g.integer(j, part_size(part))
    return i * 4 if part == "train" else 2 * i + 1


def site_info(part, j, names, start, fingerprint):
    n = part_size(part)
    span, axial, register = installation(part, j)
    if (
        type(start) is not int
        or start < 0
        or names != sorted(set(names))
        or not set(WORDS) <= set(names)
        or not all(g.read(w) >= 0 for w in names)
        or part == "train"
        and len(names) != 32
        or len(names) > 49
        or type(fingerprint) is not str
        or not re.fullmatch("[a-f0-9]{64}", fingerprint)
    ):
        raise ValueError("Different installation inventory")
    return dict(
        site=j,
        span_mA=span,
        axial_mA=axial,
        register=register,
        loads=list(LOADS[part]),
        angles=n,
        words=names,
        first_cost=start,
        first_angle=start * n,
        grid_sha256=fingerprint,
    )


def sites(db, part):
    part_size(part)
    start = 0
    result = []
    for j, row in enumerate(archive.rows(db, "sites", part)):
        if row != site_info(part, j, row["words"], start, row["grid_sha256"]):
            raise ValueError("Missing or reordered site")
        start += len(row["words"])
        result.append(row)
    if len(result) != 64 or start != SIZES[part]:
        raise ValueError("Incomplete sites")
    return result


def unpack(panel, part, job):
    """Check ordering, angle units, signed tick type, stop codes and source bytes."""
    n, width = part_size(part), len(LOADS[part])
    names = job["words"]
    count = len(names) * n
    keys = ["site", "word", "turn64", "ticks"]
    if (
        panel.column_names != keys
        or len(panel) != count
        or any(x.null_count for x in panel.columns)
    ):
        raise ValueError("Incomplete angular panel")
    values = panel.combine_chunks()
    site, words, turn, ticks = [col.chunk(0) for col in values.columns]
    if (
        site.to_pylist() != [job["site"]] * count
        or words.to_pylist() != [w for w in names for _ in range(n)]
        or turn.to_pylist() != [turn64(part, j) for j in range(n)] * len(names)
        or not str(ticks.type).startswith("list<")
        or (np.diff(ticks.offsets.to_numpy()) != width).any()
    ):
        raise ValueError("Different orientation, word, torque count or angle")
    flat = ticks.flatten()
    if str(flat.type) != "int32" or flat.null_count:
        raise ValueError("Expected signed int32 responses")
    array = flat.to_numpy().reshape(len(names), n, width).astype("<i4", copy=False)
    c.valid(array)
    if hashlib.sha256(array.tobytes()).hexdigest() != job["grid_sha256"]:
        raise ValueError("Different tick stream")
    array.flags.writeable = False
    return array


def panel(db, part, site, *, index=None):
    """Return a word → [angle, signed torque] mapping for one verified installation."""
    import pyarrow as pa

    n = part_size(part)
    g.integer(site, 64)
    job = (sites(db, part) if index is None else index)[site]
    if job["site"] != site or job["angles"] != n:
        raise ValueError("Mismatched installation index")
    batches = db.batches(
        "panels", part, offset=job["first_angle"], take=n * len(job["words"]), batch_size=4096
    )
    array = unpack(pa.Table.from_batches(list(batches)), part, job)
    return dict(zip(job["words"], array, strict=True))


def losses(values, part):
    n = part_size(part)
    if values.shape != (n, len(LOADS[part])) or values.dtype != np.dtype("<i4"):
        raise ValueError("Wrong number of angles or loads")
    c.valid(values)
    t = values.astype(np.int64)
    missing = t < -c.MAX
    beyond = (np.abs(t) > c.CLIP) & ~missing
    t[missing] = c.MISS
    t[beyond] = c.CLIP
    return dict(
        cost=np.einsum("ij,ij->j", t, t).tolist(),
        missed=missing.sum(0).tolist(),
        clipped=beyond.sum(0).tolist(),
    )


def validated(row, part):
    n = part_size(part)
    fields = ("cost", "missed", "clipped")
    if set(row) != set(fields) or any(
        type(a) is not list
        or len(a) != len(LOADS[part])
        or any(type(x) is not int or x < 0 for x in a)
        for a in row.values()
    ):
        raise ValueError("Expected one integer score per torque")
    for cost, miss, clip in zip(*(row[key] for key in fields), strict=True):
        if (
            miss + clip > n
            or cost < miss * c.MISS**2 + clip * c.CLIP**2
            or cost > miss * c.MISS**2 + (n - miss) * c.CLIP**2
        ):
            raise ValueError("Invalid miss or clipping penalty")
    return row


def outcomes(db, part):
    """All measured drawings, in the same order as the corresponding angle shards."""
    iterator = archive.rows(db, "costs", part)
    result = []
    for job in sites(db, part):
        one = {}
        for name in job["words"]:
            record = next(iterator, None)
            if record is None or record.pop("site") != job["site"] or record.pop("word") != name:
                raise ValueError("Mismatched cost order")
            one[name] = validated(record, part)
        result.append(one)
    if next(iterator, None) is not None:
        raise ValueError("Unassigned cost")
    return result


@dataclass(frozen=True)
class Surface:
    """All 32 fixed drawings. Lower is better. A choice stays fixed across settings."""

    part: str
    costs: np.ndarray

    def __post_init__(self):
        n = part_size(self.part)
        if (
            self.costs.shape != (32, 64, len(LOADS[self.part]))
            or self.costs.dtype != np.int64
            or int(self.costs.min()) < 0
            or int(self.costs.max()) > n * c.MISS**2
        ):
            raise ValueError("Bad five-tooth surface")
        self.costs.flags.writeable = False

    @property
    def scale(self):
        return part_size(self.part) * c.TICKS**2

    def worst(self, mask):
        """Return the maximum and the first setting attaining it."""
        name = word(mask)
        a = self.costs[mask]
        i, k = divmod(int(a.argmax()), a.shape[1])
        return dict(word=name, site=i, torque=LOADS[self.part][k], cost=int(a[i, k]) / self.scale)

    def moves(self, mask, width=1):
        """Every distinct toggle of one or two sites, ordered by resulting worst cost."""
        word(mask)
        if type(width) is not int or width not in (1, 2):
            raise ValueError("Choose one or two teeth")
        high = self.costs.max((1, 2))
        result = []
        for i in range(32):
            diff = i ^ mask
            if diff.bit_count() == width:
                result.append(
                    dict(
                        mask=i,
                        word=word(i),
                        teeth=[p for j, p in enumerate(POSITIONS) if diff >> j & 1],
                        change=(int(high[i]) - int(high[mask])) / self.scale,
                    )
                )
        return sorted(result, key=lambda item: (item["change"], item["word"]))

    def interactions(self):
        return tooth_interactions.analyze(self.costs.reshape(32, -1), WORDS)


def surface(db, part):
    rows = outcomes(db, part)
    return Surface(
        part, np.array([[row[w]["cost"] for row in rows] for w in WORDS], dtype=np.int64)
    )
