"""Equal-mass edits at individual teeth, indexed in the original H16 frame."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from . import small_rim as s

f, c = s.f, s.c
rows, carve = f.rows, f.rows.carve
MASKS = (451, 707, 835, 899)
N = 16
BODY = "240317-refresh-296"
MASS = 115570736


def check(program):
    if (
        not isinstance(program, (tuple, list))
        or len(program) != N
        or any(type(i) is not int or i not in MASKS for i in program)
    ):
        raise ValueError("Expected sixteen physical mask IDs")
    return tuple(program)


def period(program):
    pattern = check(program)
    return next(k for k in (1, 2, 4, 8, 16) if pattern[:k] * (N // k) == pattern)


@lru_cache(maxsize=1)
def paths():
    _, _, groups = rows.material("H16")
    pool = []
    for i in range(N):
        pool.append(
            {
                m: tuple(sorted({v for name in rows.recipe(m) for v in groups[name][i]}))
                for m in MASKS
            }
        )
    old = set()
    _, (carbon, _), _ = rows.material("H16")
    for row in pool:
        union = set().union(*row.values())
        if (
            len(set(row.values())) != 4
            or {len(v) for v in row.values()} != {24}
            or not union.isdisjoint(old)
            or any(carbon[i] & old for i in union)
        ):
            raise ValueError("Tooth choices overlap or have cross bonds")
        old.update(union)
    return tuple(pool)


def tooth_cut(program):
    """Pass the sixteen explicit carbon sets to the same valence and cap checker.

    carve.cut accepts a family of indexed rows. Its key must be in TYPES and
    is used only for lookup. Replace that temporary name in the result with
    all sixteen mask IDs to avoid implying one repeated surface row.
    """
    pattern = check(program)
    rotor, graph, _ = rows.material("H16")
    groups = tuple(row[m] for row, m in zip(paths(), pattern, strict=True))
    key = carve.TYPES[0]
    cut = carve.cut(rotor, graph, {key: groups}, (key,))
    desc = tuple(str(m) for m in pattern)
    name = rotor.key + ".individual." + ".".join(desc)
    return replace(cut, part=replace(cut.part, key=name), recipe=desc)


@dataclass(frozen=True)
class Design:
    program: tuple[int, ...]
    teeth: carve.Variant
    interior: carve.Variant
    machine: f.parts.Mesh

    @property
    def name(self):
        return "".join(str(MASKS.index(s)) for s in self.program)

    def rig(self):
        return f.Rig(self.name, self.machine)

    def description(self):
        return dict(
            **f.describe(self.rig()),
            program=list(self.program),
            period=period(self.program),
            interior=BODY,
            tooth_change_A=self.teeth.checks["center_change_angstrom"],
            body_change_A=self.interior.checks["center_change_angstrom"],
            finished_offset_A=self.interior.checks["center_offset_angstrom"],
            total_change_A=float(np.linalg.norm(total_shift(self))),
            min_hh_A=min(self.teeth.checks["min_new_hh"], self.interior.checks["min_new_hh"]),
            min_hc_A=min(
                self.teeth.checks["min_new_nonbond_hc"], self.interior.checks["min_new_nonbond_hc"]
            ),
        )


@lru_cache(maxsize=1)
def base():
    ref = rows.variant("H16", 963)
    body = s.deletion_ids()[BODY]
    return ref, s.to_original(ref, body), rows.variant("S8", 0).part


def design(program):
    pattern = check(program)
    ref, deletions, driver = base()
    tooth = tooth_cut(pattern)
    middle = c.Body(tooth.part)
    s.verify_common(ref, tooth, middle)
    cut = middle.build(s.in_part(tooth, deletions))
    finished = replace(cut.part, key=tooth.part.key + "." + BODY)
    cut = replace(cut, part=finished)
    if (
        s.outside(finished, 32) != s.outside(tooth.part, 32)
        or c.mass(driver.atoms) + c.mass(finished.atoms) != MASS
        or len(tooth.caps) != 320
        or tooth.checks["deleted_carbons"] != 384
        or finished.radius != ref.part.radius
        or np.ptp(finished.atoms.xyz[:, 2]) != np.ptp(ref.part.atoms.xyz[:, 2])
        or f.settings()["span_A"] - driver.radius - 32 <= 10.2
    ):
        raise ValueError("Different composition, envelope or contact surfaces")
    return Design(pattern, tooth, cut, f.parts.Mesh(driver, finished))


def split():
    """Partition stock and caps into a common set and one variable set per tooth.

    Keys for a cap are (retained, removed). Original atoms use (site, -1).
    The decomposition precedes the independent, contact-free body cut.
    """
    reference = tooth_cut([MASKS[0]] * N)
    unions = [set().union(*q.values()) for q in paths()]
    by_tooth = {i: j for j, sites in enumerate(unions) for i in sites}
    _, (_, hydrogen), _ = rows.material("H16")
    by_tooth.update({h: by_tooth[i] for i in list(by_tooth) for h in hydrogen[i]})
    library = {m: tooth_cut([m] * N) for m in MASKS}

    def atoms(variant):
        old = variant.retained
        return {
            **{(int(i), -1): j for j, i in enumerate(old)},
            **{(int(i), int(k)): j + len(old) for j, (i, k) in enumerate(variant.caps)},
        }

    keys = {m: atoms(item) for m, item in library.items()}
    common = set.intersection(*(set(z) for z in keys.values()))
    fixed = reference.part.atoms
    same = [j for key, j in keys[MASKS[0]].items() if key in common]
    shared = c.Atoms(fixed.numbers[same], fixed.xyz[same])
    if any(
        not np.array_equal(
            lib.part.atoms.xyz[[indices[key] for key in common]],
            fixed.xyz[[keys[MASKS[0]][key] for key in common]],
        )
        for lib, indices in zip(library.values(), keys.values(), strict=True)
    ):
        raise ValueError("Common coordinates changed")
    parts = []
    for i in range(N):
        choices = {}
        for m in MASKS:
            src = library[m].part.atoms
            idx = [
                j
                for (a, b), j in keys[m].items()
                if (a, b) not in common and by_tooth[b if b >= 0 else a] == i
            ]
            choices[m] = c.Atoms(src.numbers[idx], src.xyz[idx])
        if len({c.mass(v) for v in choices.values()}) != 1:
            raise ValueError("Different mass on a tooth")
        parts.append(choices)
    return shared, tuple(parts)


def sorted_atoms(groups):
    numbers = np.concatenate([a.numbers for a in groups])
    xyz = np.vstack([a.xyz for a in groups])
    table = np.column_stack([numbers, xyz])
    return table[np.lexsort(table.T)]


def verify_atoms(drawing, partition):
    """The edit to the core never comes within the cross-rotor cutoff."""
    common, bands = partition
    pieces = [common, *[band[m] for band, m in zip(bands, drawing.program, strict=True)]]
    actual = drawing.teeth.part.atoms
    if not np.array_equal(sorted_atoms(pieces), sorted_atoms([actual])):
        raise ValueError("Decomposition changed the rim")


def center(part):
    return carve.centered(part.atoms)[1][:2]


def total_shift(item):
    return center(item.machine.follower) - center(rows.material("H16")[0])


def moments(partition):
    """Return the exact two-component changes of first moment in mDa Å."""

    def moment(atoms):
        return np.where(atoms.numbers == 6, 12011, 1008) @ atoms.xyz[:, :2]

    band = np.array([[moment(row[m]) for m in MASKS] for row in partition[1]])
    return band - band[:, :1]


def sums(values):
    out = np.zeros((1, 2))
    for row in values:
        out = (out[:, None, :] + row).reshape(-1, 2)
    return out


def excess(offset, delta, limit):
    """Enumerate only pairs that can exceed the prescribed lateral drift.

    Split the ring into two groups and sort one group by x. The largest
    possible absolute y gives a safe lower bound on x for any violation.
    Refuse a case nearer the threshold than the numerical guard.
    """
    if (
        delta.shape != (N, 4, 2)
        or offset.shape != (2,)
        or not np.isfinite(delta).all()
        or not np.isfinite(offset).all()
        or not np.isfinite(limit)
        or limit <= 0
    ):
        raise ValueError("Unexpected first moments")
    left = sums(delta[: N // 2]) + offset
    right = sums(delta[N // 2 :])
    if left[:, 0].min() + right[:, 0].min() <= 0:
        raise ValueError("Expected positive x displacement")
    order = np.argsort(right[:, 0], kind="stable")
    right = right[order]
    guard = 1e-10
    outside = np.maximum(abs(left[:, 1] + right[:, 1].min()), abs(left[:, 1] + right[:, 1].max()))
    if outside.max() >= limit - guard:
        raise ValueError("Expected a bounded y displacement")
    first = np.searchsorted(
        right[:, 0], np.sqrt((limit - guard) ** 2 - outside**2) - left[:, 0] - guard
    )
    exclusions = []
    tested = 0
    farthest = (0.0, -1)
    for i in np.flatnonzero(first < len(right)):
        selected = right[first[i] :]
        tested += len(selected)
        d = np.hypot(*(left[i] + selected).T)
        if np.any(abs(d - limit) < guard):
            raise ValueError("Borderline imbalance")
        codes = i * len(right) + order[first[i] :]
        exclusions.extend(codes[d > limit].tolist())
        pos = int(np.argmax(d))
        if d[pos] > farthest[0]:
            farthest = float(d[pos]), int(codes[pos])
    return dict(
        pairs=tested,
        violations=len(exclusions),
        exclusion_sha256=hashlib.sha256(np.array(sorted(exclusions), "<u4").tobytes()).hexdigest(),
        worst=farthest[1] if farthest[0] > limit else None,
        max_over_A=farthest[0] if farthest[0] > limit else None,
    )


def decode(index):
    if type(index) is not int or not 0 <= index < 4**N:
        raise ValueError("Expected a 32-bit pattern")
    return tuple(MASKS[(index >> (2 * j)) & 3] for j in reversed(range(N)))


def balance(partition):
    first = design([MASKS[0]] * N)
    offsets = moments(partition)
    tooth, finished = first.teeth.part, first.machine.follower
    a, b = c.mass(tooth.atoms), c.mass(finished.atoms)
    lo = offsets.min(1).sum(0)
    hi = offsets.max(1).sum(0)

    def bound(x, scale):
        u = float(np.linalg.norm(np.maximum(abs(x + lo * scale), abs(x + hi * scale))))
        if u >= c.MAX_DRIFT:
            raise ValueError("Check component balance individually")
        return u

    before = center(rows.material("H16")[0])
    result = excess(total_shift(first), offsets / b, c.MAX_DRIFT)
    if result["worst"] is not None:
        actual = design(decode(result["worst"]))
        if abs(np.linalg.norm(total_shift(actual)) - result["max_over_A"]) > 1e-11:
            raise ValueError("Different assembled displacement")
    return dict(
        maximum=c.MAX_DRIFT,
        tooth_upper_A=bound(center(tooth) - before, 1 / a),
        interior_upper_A=bound(center(finished) - center(tooth), 1 / b - 1 / a),
        combined=result,
        within=4**N - result["violations"],
    )


def inventory():
    fixed, bands = partition = split()
    baseline = []
    for mask in MASKS:
        q = design([mask] * N)
        old = rows.variant("H16", mask)
        if (
            not np.array_equal(q.teeth.retained, old.retained)
            or not np.array_equal(q.teeth.caps, old.caps)
            or f.signature(q.teeth.part) != f.signature(old.part)
        ):
            raise ValueError("Different repeated geometry")
        verify_atoms(q, partition)
        baseline.append(q.description())
    zmin, zmax = fixed.xyz[:, 2].min(), fixed.xyz[:, 2].max()
    radius = c.radii(fixed.xyz).max()
    for tooth in bands:
        for x in tooth.values():
            if (
                np.count_nonzero(x.numbers == 6) != 2
                or np.count_nonzero(x.numbers == 1) != 10
                or c.radii(x.xyz).max() >= radius
                or x.xyz[:, 2].min() <= zmin
                or x.xyz[:, 2].max() >= zmax
            ):
                raise ValueError("Different variable sites or outside dimensions")
    return dict(
        version="mixed-teeth-1",
        masks=list(MASKS),
        programs=4**N,
        common=len(fixed),
        variable_sites_per_tooth=12,
        paths=[{str(m): list(v) for m, v in x.items()} for x in paths()],
        mass_mDa=MASS,
        reference=BODY,
        source=s.digest(s.CAD),
        bodies=s.digest(s.LIGHTER),
        common_A=[float(2 * radius), float(zmax - zmin)],
        graph=locality(partition),
        balance=balance(partition),
        repeated=baseline,
    )


def locality(partition):
    """Check that recombining the four finished drawings preserves the graph.

    Identify sites by exact element and coordinates. Removing all variable
    sites must leave the same connected graph in each of the four uniform
    patterns. No common site may have neighbours in two variable groups.
    """
    from scipy.spatial.distance import cdist

    _, bands = partition

    def sites(a):
        return list(zip(a.numbers, map(tuple, a.xyz), strict=True))

    graph = None
    attached = {}
    boundary = {}
    for m in MASKS:
        part = design([m] * N).machine.follower
        ids = sites(part.atoms)
        pos = {q: i for i, q in enumerate(ids)}
        if len(pos) != len(ids):
            raise ValueError("Overlapping positions")
        variable = {pos[q]: i for i, t in enumerate(bands) for q in sites(t[m])}
        if len(variable) != 12 * N:
            raise ValueError("Missing variable site")
        common = {
            key: j
            for j, key in enumerate(sorted(key for i, key in enumerate(ids) if i not in variable))
        }
        degrees = np.bincount(part.bonds.ravel(), minlength=len(ids))
        if not np.array_equal(degrees, np.where(part.atoms.numbers == 1, 1, 4)):
            raise ValueError("Unexpected degree")
        links = []
        local = {}
        for i, j in part.bonds:
            if i not in variable and j not in variable:
                links.append(sorted((common[ids[i]], common[ids[j]])))
            elif i in variable and j in variable:
                if variable[i] != variable[j]:
                    raise ValueError("Linked different teeth")
            else:
                if i in variable:
                    i, j = j, i
                t = variable[j]
                a = common[ids[i]]
                if attached.setdefault(a, t) != t:
                    raise ValueError("Shared boundary")
                local[a] = local.get(a, 0) + 1
        if graph is None:
            graph = (common, sorted(links))
            boundary = local
            u, v = np.asarray(links).T
            n = len(common)
            adj = c.sparse.coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n))
            if c.csgraph.connected_components(adj, directed=False, return_labels=False) != 1:
                raise ValueError("Disconnected common subgraph")
        if graph != (common, sorted(links)) or boundary != local:
            raise ValueError("Different shared graph or connection counts")
    pieces = [np.vstack([part.xyz for part in band.values()]) for band in bands]
    nearest = float(min(cdist(x, y).min() for j, x in enumerate(pieces) for y in pieces[:j]))
    if nearest <= 1.8:
        raise ValueError("Variable sites can affect another tooth's caps")
    return dict(
        common_sites=len(common),
        common_bonds=len(links),
        boundary=len(boundary),
        min_cross_A=nearest,
    )
