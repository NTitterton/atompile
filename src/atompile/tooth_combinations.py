"""Use a draft and all single-tooth edits to choose a complete equal-mass gear.

Costs for probes are integer sums of squared torque deviations before
the global imbalance penalty. The penalty is known from the word alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np

from . import pattern_costs as c

game = c.game
N = c.N
INDEX = np.arange(N)
WEIGHTS = 4 ** INDEX[::-1]
ACTIONS = np.repeat(INDEX, 4)
CUTS = np.tile(np.arange(4), N)
RADIX = np.array([64, 16, 4, 1])
ARMS = ("draft", "single", "separate", "independent", "greedy", "nearest", "corrected")
ORDERS = ("physical", "ranked")


def digits(word):
    return np.array(c.ring.digits(game.read(word)))


def encode(row):
    return game.name(c.ring.code(row.tolist()))


def changes(seq):
    """Keep a fixed tooth-major index. Sixteen entries alias the unchanged draft."""
    if seq.shape != (16,) or seq.dtype.kind not in "iu" or not ((seq >= 0) & (seq < 4)).all():
        raise ValueError("Expected an integer cut at each tooth")
    expanded = np.tile(seq, (64, 1))
    expanded[np.arange(64), ACTIONS] = CUTS
    return expanded


def observed(terms, seq):
    """Use the fixed cyclic windows. A missing angle has its original penalty."""
    if terms.dtype != np.int64 or terms.shape != (8, 16, 256):
        raise ValueError("Expected eight exact torque tables")
    if (
        seq.ndim != 2
        or seq.shape[1] != 16
        or seq.dtype.kind not in "iu"
        or not ((seq >= 0) & (seq < 4)).all()
    ):
        raise ValueError("Expected a matrix of cut digits")
    values = seq[:, c.WIN] @ RADIX
    return terms[:, INDEX, values].sum(-1).T


@lru_cache(maxsize=1)
def compatible():
    """At most one chosen tooth can enter any four-tooth window."""
    rows = []
    for size in range(5):
        for subset in combinations(range(N), size):
            row = np.isin(INDEX, subset)
            if np.max(row[c.WIN].sum(-1)) <= 1:
                rows.append(row)
    result = np.stack(rows)
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class Feedback:
    draft: str
    phases: int
    costs: np.ndarray

    def __post_init__(self):
        if type(self.phases) is not int or self.phases not in (1, 2):
            raise ValueError("Expected one or two 256-angle phases")
        m = self.costs
        if m.shape != (16, 4, 8) or m.dtype != np.int64 or m.min() < 0 or m.max() > self.fine:
            raise ValueError("Invalid readings")
        copies = m[INDEX, self.start]
        if not (copies == copies[0]).all():
            raise ValueError("Expected identical costs for the unchanged drawing")
        m.flags.writeable = False

    @property
    def start(self):
        return digits(self.draft)

    @property
    def denom(self):
        return self.phases * c.DENOM

    @property
    def fine(self):
        return self.phases * c.ANGLES * c.ILLEGAL**2

    @property
    def original(self):
        return self.costs[0, self.start[0]]

    @property
    def delta(self):
        return self.costs - self.original

    def pack(self):
        keep = self.start[ACTIONS] != CUTS
        return dict(
            draft=self.draft,
            phases=self.phases,
            costs=np.vstack((self.original, self.costs.reshape(64, 8)[keep])).tolist(),
        )

    @classmethod
    def unpack(cls, item):
        if set(item) != {"draft", "phases", "costs"}:
            raise ValueError("Unexpected observation fields")
        seq = digits(item["draft"])
        values = item["costs"]
        if (
            type(values) is not list
            or len(values) != 49
            or any(
                type(row) is not list
                or len(row) != 8
                or any(type(x) is not int or not 0 <= x <= 2 * c.MISS**2 * c.ANGLES for x in row)
                for row in values
            )
        ):
            raise ValueError("Invalid probe list")
        keep = seq[ACTIONS] != CUTS
        table = np.tile(np.array(values[0], dtype=np.int64), (64, 1))
        table[keep] = values[1:]
        return cls(item["draft"], item["phases"], table.reshape(16, 4, 8))

    @classmethod
    def measure(cls, word, terms, phases):
        scores = observed(terms, changes(digits(word)))
        return cls(word, phases, scores.reshape(16, 4, 8))

    @property
    def order(self):
        """Rank all physical digits by mean probe cost. Break ties by lower cut."""
        return self.costs.sum(-1).argsort(axis=-1, kind="stable")

    def add(self, seq):
        """Predict the combined load vector assuming all edits act independently."""
        if (
            seq.ndim != 2
            or seq.shape[1] != 16
            or seq.dtype.kind not in "iu"
            or not ((seq >= 0) & (seq < 4)).all()
        ):
            raise ValueError("Invalid combined edits")
        return self.original + self.delta[INDEX, seq].sum(1)


def pick(probe, options, blocked, *, worst=False):
    estimates = probe.add(options)
    codes = options @ WEIGHTS
    for i, key in enumerate(codes.tolist()):
        if key in blocked:
            estimates[i] += probe.fine
    total = estimates.sum(1)
    keys = (codes, total, estimates.max(1)) if worst else (codes, total)
    return options[np.lexsort(keys)[0]]


def candidates(probe, blocked):
    """Four ways to combine the same evidence. The greedy variant targets worst load."""
    single = pick(probe, changes(probe.start), blocked)
    best = probe.order[:, 0]
    mix = np.where(compatible(), best, probe.start)
    separate = pick(probe, mix, blocked)
    greedy = best
    for _ in range(N):
        step = pick(probe, changes(greedy), blocked, worst=True)
        if np.array_equal(greedy, step):
            break
        greedy = step
    return dict(
        draft=probe.draft,
        single=encode(single),
        separate=encode(separate),
        independent=encode(best),
        greedy=encode(greedy),
    )


def corrected(probe, neighbor, blocked, reverse=False):
    """Transfer interactions from one training site, replace every single-edit effect.

    The public neighbor is a *single* phase. Multiply it by the phase count
    of the new observation, then add one unary factor per tooth. Subtracting
    a common constant from a unary leaves its minimizing patterns unchanged.
    """
    anchor = Feedback.measure(probe.draft, neighbor, 1)
    terms = {scope: vec.tolist() for scope, vec in zip(c.WINDOWS, neighbor.sum(0), strict=True)}
    if probe.phases == 2:
        terms = {key: [v * 2 for v in costs] for key, costs in terms.items()}
    diff = probe.delta.sum(-1) - probe.phases * anchor.delta.sum(-1)
    for i, row in enumerate(diff):
        terms[i,] = (row - row.min()).tolist()
    return c.optimum(terms, blocked, reverse=reverse)["word"]


def menu(probe, prior, neighbor, blocked, reverse=False):
    game.read(prior)
    return dict(
        **candidates(probe, blocked),
        nearest=prior,
        corrected=corrected(probe, neighbor, blocked, reverse),
    )


# Four new pairs on the same installation ellipse, measured on both grids.
OFFSETS = ((38, 277), (-92, 115), (-38, -277), (92, -115))
FIRST = 713
BANDS = 15
LOCATIONS = tuple(
    (81500 + dx, -5750 + dy, register) for dx, dy in OFFSETS for register in game.REGISTERS
)
TEST = tuple(
    game.Request(*loc, 0, FIRST + game.STEP * band) for loc in LOCATIONS for band in range(BANDS)
)


def order(ordering, probe):
    if ordering not in ORDERS:
        raise ValueError("Unknown digit order")
    return probe.order if ordering == "ranked" else np.tile(np.arange(4), (16, 1))


def codebook(probe):
    """Encode the three best cuts and the log gaps to the best. Fourth cut by exclusion."""
    ids = probe.order
    ordered = np.take_along_axis(probe.costs.sum(-1), ids, axis=-1)
    spread = (ordered[:, 1:] - ordered[:, :1]) // (8 * probe.denom)

    def gaps(row):
        # bit length of (floor(spread) + 1) minus one equals floor(log2(1+spread)).
        return "".join(str(min(9, (x + 1).bit_length() - 1)) for x in row)

    return " ".join(
        "".join(map(str, seq[:3])) + "/" + gaps(delta)
        for seq, delta in zip(ids.tolist(), spread.tolist(), strict=True)
    )


def prompt(q, probe, ordering):
    order(ordering, probe)
    if not isinstance(q, game.Request):
        raise ValueError("Missing physical request")
    action = "cost rank 0-3" if ordering == "ranked" else "cut ID 0-3"
    robust = encode(probe.costs.max(-1).argmin(-1))
    original = " ".join(str(min(999999, int(score) // probe.denom)) for score in probe.original)
    return "\n".join(
        [
            f"S8/H16. Minimize mean square input torque error across angles against half the load. Limit center shift to 0.05 angstrom. Spacing {q.span}, axial {q.axial} milliangstrom, register {q.register}.",
            f"Tester T maximizes error. Codes 0-7 alternate + and - at {q.first} to {q.first + 75} by 25 pN nm.",
            f"Draft {probe.draft}. Each tooth shows top 3 cuts by mean single edit cost then gaps to ranks 1,2,3 in log2 bins.",
            codebook(probe),
            f"Best cuts by worst single edit cost {robust}. Draft costs in order {original}.",
            f"Predict {action} at each tooth, then T. Cut IDs break ties.",
        ]
    )
