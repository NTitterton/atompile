"""Count shared starts, credit useful work and keep the five individual pass masks."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass

import numpy as np

from . import brake as energy
from . import brake_design as d

s, loads = d.s, d.loads
N = s.N
S = d.SCALE
WIDTH = len(loads.LOADS)
ORDER = ("supply", "work", "uniform")
DURATION = np.where(np.isin(np.arange(N) % 8, [2, 3]), 16.5, 16.0)
ALL = (1 << N) - 1


def combined(masks):
    if len(masks) != WIDTH or any(type(i) is not int or not 0 <= i <= ALL for i in masks):
        raise ValueError("Need five sets of 128 launches")
    valid = ALL
    for v in masks:
        valid &= v
    return valid


def quantize(a):
    return np.floor(a * S + 0.5).astype(np.int64)


def fraction(uniform, supply):
    """Nearest millionth. Reject inconsistent input before division."""
    if np.any(supply <= 0) or np.any(supply > 400 * S) or np.any(uniform < 0):
        raise ValueError("Invalid work or supply")
    return np.minimum(S, (uniform * S + supply // 2) // supply)


@dataclass(frozen=True)
class Result:
    masks: tuple[int, ...]
    sums: np.ndarray
    trace: str

    def __post_init__(self):
        if type(self.masks) is not tuple:
            raise ValueError("Expected an immutable mask for each load")
        mask = combined(self.masks)
        if (
            not isinstance(self.sums, np.ndarray)
            or self.sums.dtype != np.int64
            or self.sums.shape != (mask.bit_count(), len(ORDER))
            or not d.fingerprint(self.trace)
        ):
            raise ValueError("Missing robust starts or changed digest")
        supply, work, uniform = self.sums.T
        if (
            np.any(supply <= 0)
            or np.any(supply > WIDTH * 80 * S)
            or np.any(uniform < 0)
            or np.any(work > WIDTH * 81 * S)
            or np.any(uniform > work)
            or np.any(work * 1000 > supply * 1011 + 2011)
        ):
            raise ValueError("Invalid five-brake energy sums")
        self.sums.flags.writeable = False

    @property
    def robust(self):
        return combined(self.masks)

    def rewards(self):
        out = np.zeros(N, np.int64)
        supply, _, uniform = self.sums.T
        out[s.flags(self.robust)] = fraction(uniform, supply)
        return out

    def totals(self):
        return self.rewards().reshape(16, 8).sum(1).tolist()

    def summary(self):
        rewards = self.rewards()
        return dict(
            survived=[x.bit_count() for x in self.masks],
            robust=self.robust.bit_count(),
            credit=int(rewards.sum()),
            score=int(rewards.sum()) / (S * N),
        )

    def pack(self):
        return [
            [f"{v:032x}" for v in self.masks],
            base64.b64encode(self.sums.astype("<u4").tobytes()).decode("ascii"),
            self.trace,
        ]

    @classmethod
    def unpack(cls, doc):
        if (
            not isinstance(doc, list)
            or len(doc) != 3
            or not isinstance(doc[0], list)
            or len(doc[0]) != WIDTH
            or any(type(v) is not str or len(v) != 32 for v in doc[0])
            or type(doc[1]) is not str
            or len(doc[1]) > 2048
        ):
            raise ValueError("Expected masks, energy sums and trace")
        raw = base64.b64decode(doc[1], validate=True)
        a = np.frombuffer(raw, "<u4").astype(np.int64).reshape(-1, 3)
        row = cls(tuple(int(v, 16) for v in doc[0]), a, doc[2])
        if row.pack() != doc:
            raise ValueError("Noncanonical launch record")
        return row


def from_measures(masks, signals, trace):
    if (
        signals.shape != (WIDTH, N, len(ORDER))
        or signals.dtype != np.float64
        or not np.isfinite(signals).all()
    ):
        raise ValueError("Expected three finite measurements per trial")
    use = s.flags(combined(masks))
    a = signals[:, use, :]
    supply, work, uniform = np.moveaxis(a, -1, 0)
    if (
        np.any(supply <= 0)
        or np.any(supply > 80)
        or np.any(work < 0)
        or np.any(work > supply * (1.01 + 1e-8))
        or np.any(uniform < 0)
        or np.any(uniform > work + np.maximum(1e-10, 5.0e-8 * work))
    ):
        raise ValueError("Inconsistent motion energy")
    a[:, :, 2] = np.minimum(work, uniform)
    return Result(tuple(masks), quantize(a.sum(0)), trace)


def receiver(raw):
    """Use the average torque times net output travel on each launch.

    The speed-controlled cold ramp adds half a pitch to the elapsed time.
    Throughput is signed forward motion divided by target speed times duration.
    """
    if raw.dtype != np.float64 or raw.shape != (WIDTH, N, len(s.pilot.COLUMNS)):
        raise ValueError("Need all five complete indexed motion tables")
    accepted = s.pilot.labels(raw)
    masks = tuple(s.mask(row) for row in accepted)
    advance = energy.PITCH_RAD * DURATION * raw[:, :, 3]
    uniform = raw[:, :, 11] * advance / energy.EV_TO_PN_NM
    signals = np.stack((raw[:, :, 8], raw[:, :, 12], uniform), axis=-1)
    trace = hashlib.sha256(raw.astype("<f8", copy=False).tobytes()).hexdigest()
    return from_measures(masks, signals, trace)


def direct(band, panel):
    """Use the original direct solver grades and brake decomposition."""
    if panel not in loads.PANELS or len(band) != WIDTH:
        raise ValueError("Expected a complete direct panel")
    values = np.zeros((WIDTH, N, len(ORDER)), np.float64)
    masks = []
    for i, level in enumerate(band):
        mask = 0
        if set(level[panel]) != set(loads.CODE):
            raise ValueError("Incomplete direct starts")
        for j, key in enumerate(loads.CODE):
            row = level[panel][key]
            if row["ok"]:
                mask |= 1 << j
                values[i, j] = [row[k + "_eV"] for k in ORDER]
        masks.append(mask)
    return from_measures(
        masks, values, hashlib.sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()
    )


def common(row, mask):
    if type(mask) is not int or mask < 0 or mask & ~row.robust:
        raise ValueError("Only shared successes allowed")
    if not mask:
        return None
    chosen = s.flags(mask)[s.flags(row.robust)]
    a, b, c = map(int, row.sums[chosen].sum(axis=0))
    return dict(
        supply_u_eV=a, work_u_eV=b, uniform_u_eV=c, work_fraction=b / a, uniform_fraction=c / a
    )


def paired(first, second):
    use = first.robust & second.robust
    return dict(
        successful=use.bit_count(),
        gain=(second.robust & ~first.robust).bit_count(),
        loss=(first.robust & ~second.robust).bit_count(),
        neither=(ALL ^ (first.robust | second.robust)).bit_count(),
        first=common(first, use),
        second=common(second, use),
    )


def dual(left, right):
    """Both resolutions must accept each brake. Keep each score on that intersection."""
    mask = left.robust & right.robust
    keep = s.flags(mask)
    credit = sum(int(r.rewards()[keep].sum()) for r in (left, right))
    return dict(
        robust=mask.bit_count(), credit=credit, score=credit / (2 * S * N), mask=f"{mask:032x}"
    )


def population(names, data):
    if (
        not names
        or len(names) != len(set(names))
        or type(data) is not list
        or len(data) != len(names)
    ):
        raise ValueError("Expected one record per distinct gear")
    rows = {}
    for word, row in zip(names, data, strict=True):
        s.number(word)
        if not isinstance(row, list) or len(row) != 2 or row[0] != word:
            raise ValueError("Different measurement order")
        rows[word] = Result.unpack(row[1])
    return rows


def summary(rows):
    if not rows:
        raise ValueError("Expected at least one drawing")
    detail = {w: r.summary() for w, r in rows.items()}
    amounts = [r["robust"] for r in detail.values()]
    best = min(rows, key=lambda k: (-detail[k]["robust"], -detail[k]["credit"], k))
    utility = min(rows, key=lambda k: (-detail[k]["credit"], k))
    return dict(
        drawings=len(rows),
        launches=len(rows) * N * WIDTH,
        robust=sum(amounts),
        total_credit=sum(r["credit"] for r in detail.values()),
        passes=[sum(r["survived"][i] for r in detail.values()) for i in range(WIDTH)],
        by_count=dict(word=best, **detail[best]),
        by_score=dict(word=utility, **detail[utility]),
    )
