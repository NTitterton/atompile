"""An upper bound on the torsion score of every H16 carbon deletion set.

Treat the coordinates and a proposed displacement field as binary rationals.
Charge each deleted link at most once, including the central carbon when a
two-hop path is unique. Flow conservation, rather than optimality, certifies the bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from . import body_cuts as cuts
from . import body_response as springs

CARBON = 12011
H = 1008
UNIT = CARBON + 4 * H
SCALE = 2_000_000
MAX_PRICE = 600_000


def centers(n, first, second):
    """Charge a center only for a unique path. Multiple paths leave both endpoints necessary."""
    adj = [[] for _ in range(n)]
    for i, j in first.tolist():
        adj[i].append(j)
        adj[j].append(i)
    middle = {}
    for a, col in enumerate(adj):
        for i, j in combinations(sorted(col), 2):
            if i == j:
                raise ValueError("Repeated neighbor")
            middle[i, j] = -1 if (i, j) in middle else a
    for i, j in first.tolist():
        middle.pop((i, j), None)
    if sorted(middle) != [tuple(x) for x in second.tolist()]:
        raise ValueError("Different two-hop edges")
    return np.array([middle[i, j] for i, j in second.tolist()], dtype=int)


@dataclass
class Stock:
    x: np.ndarray
    free: np.ndarray
    hub: np.ndarray
    rim: np.ndarray
    first: np.ndarray
    second: np.ndarray
    mid: np.ndarray
    ids: np.ndarray
    mass: int

    @property
    def edges(self):
        return np.vstack((self.first, self.second))

    def original(self):
        return springs.response(self.x, self.first, self.second, self.hub, self.rim)

    def check(self, v):
        if not (
            v.shape == self.x.shape
            and v.dtype == np.float64
            and np.isfinite(v).all()
            and np.all(v[self.hub] == 0)
            and np.array_equal(v[self.rim], springs.modes(self.x[self.rim]))
        ):
            raise ValueError("Wrong trial field or clamps")


def stock():
    driver, b = cuts.stock()
    sites, first, second = springs.edges(b.z, b.base.bonds)
    x = b.xyz[sites]
    r = cuts.radii(x)
    mid = centers(len(x), first, second)
    if springs.WEIGHT != 0.25 or len(sites) * UNIT - 2 * H * len(first) != cuts.mass(b.base.atoms):
        raise ValueError("Different material")
    free = np.flatnonzero(b.allowed[sites])
    if not (
        np.array_equal(sites[free], b.sites)
        and np.all(r[free] > springs.INNER)
        and np.all(r[free] < springs.OUTER)
    ):
        raise ValueError("Different editable sites")
    return Stock(
        x,
        free,
        r <= springs.INNER,
        r >= springs.OUTER,
        first,
        second,
        mid,
        b.sites,
        cuts.mass(driver.atoms) + cuts.mass(b.base.atoms),
    )


def scaled_ints(x):
    """One common denominator exactly represents all recorded floats."""
    if x.dtype != np.float64 or x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite 3D vectors")
    values = [t.as_integer_ratio() for t in x.ravel().tolist()]
    denominator = max(b for _, b in values)
    terms = iter(a * (denominator // b) for a, b in values)
    return denominator, list(zip(terms, terms, terms, strict=True))


def exact_costs(state, v):
    """Outward integer bounds in units of 1/SCALE squared angstrom per radian squared."""
    state.check(v)
    _, x = scaled_ints(state.x)
    d, y = scaled_ints(v)
    low = []
    high = 0
    for k, (i, j) in enumerate(state.edges.tolist()):
        dx = [x[i][axis] - x[j][axis] for axis in range(3)]
        du = [y[i][axis] - y[j][axis] for axis in range(3)]
        top = sum(a * b for a, b in zip(dx, du, strict=True)) ** 2 * SCALE
        bottom = sum(a * a for a in dx) * d**2 * (1 if k < len(state.first) else 4)
        value, left = divmod(top, bottom)
        low.append(value)
        high += value + (left > 0)
    return np.asarray(low, dtype=np.int64), high


def incidence(state):
    """Triples for two-hop terms because losing the middle atom also removes the spring."""
    reverse = np.full(len(state.x), -1, int)
    reverse[state.free] = np.arange(len(state.free))
    links = state.edges
    unique = state.mid >= 0
    i = reverse[np.r_[links.ravel(), state.mid[unique]]]
    j = np.r_[np.arange(len(links)).repeat(2), np.arange(len(state.first), len(links))[unique]]
    return i[i >= 0], j[i >= 0]


@dataclass
class Bound:
    n: int
    m: int
    first: int
    u: np.ndarray
    v: np.ndarray
    cost: np.ndarray
    ceiling: int
    required: int

    def network(self, price):
        if type(price) is not int or not 0 <= price <= MAX_PRICE or price * self.n >= 2**31 - 1:
            raise ValueError("Unsafe flow price")
        # Every site is supplied by one edge of capacity price.
        size = 2 + self.n + self.m
        capacity = self.cost.copy()
        capacity[: self.first] += 2 * H * price // UNIT
        if not np.all((capacity >= 0) & (capacity < 2**31 - 1)):
            raise ValueError("Unsafe link capacity")
        sites = np.arange(self.n) + 1
        terms = np.arange(self.m) + 1 + self.n
        a = np.r_[np.zeros(self.n, dtype=int), 1 + self.u, terms]
        b = np.r_[sites, 1 + self.n + self.v, np.full(self.m, size - 1, dtype=int)]
        d = np.r_[np.full(self.n, price), np.full(len(self.u), price + 1), capacity]
        mat = sparse.csr_matrix((d, (a, b)), shape=(size, size), dtype=np.int32)
        if mat.nnz != len(d):
            raise ValueError("Repeated edges")
        return mat

    def cert(self, price, distribution):
        """Any feasible allocation of site charges to lost links proves an upper bound."""
        if (
            type(price) is not int
            or not 0 <= price <= MAX_PRICE
            or not (
                distribution.shape == self.u.shape
                and distribution.dtype.kind in "ui"
                and np.all(distribution >= 0)
                and np.all(distribution <= price)
                and len(distribution) * price < 2**50
            )
        ):
            raise ValueError("Invalid allocation")
        src = np.bincount(self.u, weights=distribution, minlength=self.n)
        dst = np.bincount(self.v, weights=distribution, minlength=self.m)
        maximum = self.cost.copy()
        maximum[: self.first] += 2 * H * price // UNIT
        if np.any(src > price) or np.any(dst > maximum):
            raise ValueError("Infeasible allocation")
        amount = sum(map(int, distribution))
        removal = max(0, (amount - self.n * price) * UNIT + self.required * price)
        return dict(
            price=price,
            flow=amount,
            numerator=self.ceiling * UNIT - removal,
            denominator=SCALE * UNIT,
        )

    def solve(self, price):
        net = self.network(price)
        end = net.shape[0] - 1
        solution = maximum_flow(net, 0, end)
        paid = solution.flow[1 + self.u, 1 + self.n + self.v]
        charges = np.asarray(paid).ravel().astype(np.int64)
        proof = self.cert(price, charges)
        if proof["flow"] != solution.flow_value:
            raise ValueError("Flow mismatch")
        gap = net - solution.flow
        gap.eliminate_zeros()
        reach = breadth_first_order(gap, 0, directed=True, return_predecessors=False)
        if end in reach:
            raise ValueError("Unexpected residual path")
        removed = np.zeros(self.n, dtype=bool)
        removed[reach[(reach >= 1) & (reach <= self.n)] - 1] = True
        lost = np.bincount(self.v[removed[self.u]], minlength=self.m) > 0
        mass = int(UNIT * removed.sum() - 2 * H * lost[: self.first].sum())
        return dict(**proof, proposal_mDa=mass, count=int(removed.sum())), charges, removed


def saving(mass, percent):
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("Bad budget")
    return mass - mass * percent // 100


def problem(state, v, percent=cuts.BUDGET):
    cost, ceiling = exact_costs(state, v)
    u, w = incidence(state)
    return Bound(
        len(state.free),
        len(cost),
        len(state.first),
        u,
        w,
        cost,
        ceiling,
        saving(state.mass, percent),
    )


def select(bound):
    """Try successive prices on both sides of the requested mass saving.

    This suggests useful certificates. It does not require global optimality.
    """
    low, high = 0, MAX_PRICE
    best = None
    trace = []
    while low <= high:
        price = (low + high) // 2
        result, charges, indices = bound.solve(price)
        trace.append(result)
        if best is None or result["numerator"] < best[0]["numerator"]:
            best = result, charges, indices
        if result["proposal_mDa"] >= bound.required:
            high = price - 1
        else:
            low = price + 1
    return *best, trace


def masked(bound, erased):
    if erased.shape != (bound.n,) or erased.dtype.kind != "b":
        raise ValueError("Wrong removal vector")
    return np.bincount(bound.v[erased[bound.u]], minlength=bound.m) > 0


def interpolate(bound, below, above):
    low, lo = below
    high, hi = above
    if not low < bound.required <= high or high == low:
        raise ValueError("Missing mass bracket")
    mix = (bound.required - low) / (high - low)
    gone = (1 - mix) * masked(bound, lo) + mix * masked(bound, hi)
    erased = (1 - mix) * lo + mix * hi
    return erased, gone


def pair(bound):
    """Sample cuts bracketing the target. Interpolation guides the next trial field."""
    high = MAX_PRICE
    low = 0
    below = (0, np.zeros(bound.n, bool))
    top, _, all_high = bound.solve(high)
    above = (top["proposal_mDa"], all_high)
    if above[0] < bound.required:
        return None
    best = None
    for _ in range(12):
        price = (low + high) // 2
        result, _, mask = bound.solve(price)
        if best is None or result["numerator"] < best["numerator"]:
            best = result
        if result["proposal_mDa"] >= bound.required:
            high = price
            above = (result["proposal_mDa"], mask)
        else:
            low = price
            below = (result["proposal_mDa"], mask)
    return best, interpolate(bound, below, above)


class Field:
    """Minimize a weighted sum of spring energies. Keep supports exactly fixed."""

    def __init__(self, state):
        self.state = state
        self.op = springs.rigidity(state.x, state.edges)
        self.base = np.r_[np.ones(len(state.first)), np.full(len(state.second), 0.25)]
        self.initial = np.where(state.rim[:, None], springs.modes(state.x), 0.0)
        self.movable = ~(state.hub | state.rim)
        self.op_free = self.op[:, np.repeat(self.movable, 3)]
        self.rhs = self.op @ self.initial.ravel()
        self.i, self.j = incidence(state)

    def equilibrium(self, gone):
        if gone.shape != self.base.shape or not np.all((gone >= -1e-12) & (gone <= 1 + 1e-12)):
            raise ValueError("Expected a convex combination")
        weights = self.base * np.maximum(0.001, 1 - gone)
        matrix = self.op_free.T @ sparse.diags(weights) @ self.op_free
        rhs = -(self.op_free.T @ (weights * self.rhs))
        solve = sparse.linalg.splu(
            matrix.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        y = self.initial.copy()
        y[self.movable] = solve.solve(rhs).reshape(-1, 3)
        self.state.check(y)
        return y

    def estimate(self, v, percent=cuts.BUDGET):
        w = self.base * (self.op @ v.ravel()) ** 2
        cost = np.floor(w * SCALE).astype(np.int64)
        mass = self.state.mass
        return Bound(
            len(self.state.free),
            len(cost),
            len(self.state.first),
            self.i,
            self.j,
            cost,
            int(np.ceil(w * SCALE).sum()),
            saving(mass, percent),
        )

    def steps(self, repeats, percent=cuts.BUDGET):
        gone = np.zeros(len(self.base))
        occ = np.zeros(len(self.state.free))
        for index in range(repeats):
            v = self.equilibrium(gone)
            proposal = pair(self.estimate(v, percent))
            if proposal is None:
                break
            best, (erased, lost) = proposal
            yield index, v, best, occ.copy(), gone.copy()
            a = 2 / (index + 6)
            gone += a * (lost - gone)
            occ += a * (erased - occ)


def rounded(state, v):
    """Store displacements on an exact dyadic grid except for the boundary conditions."""
    state.check(v)
    z = v.copy()
    free = ~(state.hub | state.rim)
    z[free] = np.rint(z[free] * 2**22) / 2**22
    return z
