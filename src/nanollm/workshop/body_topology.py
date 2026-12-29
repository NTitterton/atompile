"""Cut H16 one set of carbon sites at a time, without a slot template.

The mass limit, atom numbering and geometric acceptance checks come from
body_cuts. The surrogate and its boundary conditions come from body_response.
Only the proposed deletion set and its projection change here.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from . import body_cuts as c
from . import body_response as v

ATTEMPTS = 512
SEEDS = (240317, 240318, 240319)
ARMS = ("fixed", "updated")
WIDTHS = (2.5, 3.5, 4.25)
AXIAL = (0.0, 1.0, 1.5)
PARENTS = 4


def shares(body, cut=None):
    """Split the minimized spring energy equally between each link's endpoints."""
    rotor = body.base if cut is None else cut.part
    sites, first, second = v.edges(rotor.atoms.numbers, rotor.bonds)
    x = rotor.atoms.xyz[sites]
    r = c.radii(x)
    stats, u = v.response(x, first, second, r <= v.INNER, r >= v.OUTER)
    links = np.vstack((first, second))
    lengths = v.rigidity(x, links) @ u.ravel()
    energy = lengths**2 * np.r_[np.ones(len(first)), np.full(len(second), v.WEIGHT)]
    values = np.bincount(links.ravel(), np.repeat(energy / 2, 2), minlength=len(sites))
    if not math.isclose(float(values.sum()), stats["score_A2"], rel_tol=1e-9, abs_tol=1e-7):
        raise ValueError("Unbalanced spring shares")
    # Carbon IDs always refer to the same stock, even after capping.
    original = sites if cut is None else cut.retained[sites]
    if not np.all(body.z[original] == 6) or not np.array_equal(body.xyz[original], x):
        raise ValueError("Different carbon positions")
    stored = np.full(len(body.z), -1.0)
    stored[original] = values
    return stats, stored[body.sites]


@lru_cache(maxsize=len(WIDTHS) * len(AXIAL))
def weights(width, axial):
    """Average over the original editable centers. Store only nearby pairs."""
    if width not in WIDTHS or axial not in AXIAL:
        raise ValueError("Unknown smoothing")
    _, body = c.stock()
    points = body.xyz[body.sites] * [1.0, 1.0, axial]
    tree = cKDTree(points)
    w = tree.sparse_distance_matrix(tree, 3 * width, output_type="coo_matrix").tocsr()
    w.data = np.exp(-0.5 * (w.data / width) ** 2)
    return w


def smooth(values, width, axial):
    w = weights(width, axial)
    if values.shape != (w.shape[0],) or not np.isfinite(values).all():
        raise ValueError("Invalid scores")
    num = w @ np.maximum(0.0, values)
    den = w @ (values >= 0).astype(float)
    # A deleted site can be isolated, but a present site includes itself.
    if not np.all(den[values >= 0] >= 1):
        raise ValueError("Absent center")
    return np.round(np.log(np.maximum(1.0e-8, num / np.maximum(1.0e-12, den))), 8)


def balance(x, removed, ranking, n):
    """Tilt the cutoff to center the proposed deletion set before capping.

    The actual acceptance test uses the final masses and all hydrogen sites.
    """
    if (
        type(n) is not int
        or not 0 < n <= int((~removed).sum())
        or x.shape != (len(removed), 2)
        or ranking.shape != removed.shape
        or removed.dtype.kind != "b"
        or not np.isfinite(ranking).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Impossible selection")
    length = x / 22.0
    prior = length[removed].sum(0)
    remaining = np.flatnonzero(~removed)
    local = length[remaining]
    cost = ranking[remaining]
    shift = np.zeros(2)
    best = None
    step = 1.0
    for _ in range(50):
        key = np.round(cost + local @ shift, 10)
        order = np.argsort(key, kind="stable")[:n]
        imbalance = prior + local[order].sum(0)
        squared = float(imbalance @ imbalance)
        if best is None or squared < best[0]:
            best = (squared, remaining[order])
        if squared < 2:
            break
        shift += step * imbalance / 800
        step *= 0.95
    return np.sort(best[1])


def project(body, old, add):
    """Expand past weak sites then shrink until there are no converging caps.

    'old' and 'add' index original atom IDs. Never restore a carbon already
    absent from the parent. Both passes move monotonically.
    """
    if (
        old.ndim != 1
        or add.ndim != 1
        or old.dtype.kind not in "iu"
        or add.dtype.kind not in "iu"
        or not len(add)
    ):
        raise ValueError("Need carbon indices")
    old = old.astype(np.int64, copy=False)
    add = add.astype(np.int64, copy=False)
    all_ids = np.concatenate((old, add))
    if (
        all_ids.min() < 0
        or all_ids.max() >= len(body.z)
        or len(np.unique(all_ids)) != len(all_ids)
        or not body.allowed[all_ids].all()
    ):
        raise ValueError("Invalid proposed removal")
    parent = np.zeros(len(body.z), bool)
    parent[old] = True
    state = parent.copy()
    state[add] = True
    for _ in range(64):
        degree = np.bincount(body.u[~state[body.v]], minlength=len(state))
        weak = (~state) & body.allowed & (degree < 2)
        if not weak.any():
            break
        state[weak] = True
    else:
        raise c.Rejected("growth limit")
    for _ in range(64):
        degree = np.bincount(body.u[~state[body.v]], minlength=len(state))
        weak = (~state) & (body.z == 6) & (degree < 2)
        restore = state & (degree >= 2)
        restore[body.v[weak[body.u]]] = True
        restore &= state & ~parent
        if not restore.any():
            if weak.any() or (state & (degree >= 2)).any():
                raise c.Rejected("boundary")
            return np.flatnonzero(state)
        state[restore] = False
    raise c.Rejected("restoration limit")


@dataclass
class State:
    id: int
    total: int
    value: float
    field: np.ndarray


def compare(row, base):
    # A two-point loss of relative stiffness per point of pair mass saved
    # is the line through the original drawing and the 90/80 target.
    return (-(row.value / base.value + 2.0 * (1.0 - row.total / base.total)), row.total, row.id)


def bucket(row, base):
    return 100 * (base.total - row.total) // base.total


def put(groups, row, base):
    if row.total > base.total or c.eligible(row.total, base.total):
        raise ValueError("Parent outside the intermediate range")
    band = groups[bucket(row, base)]
    band.append(row)
    band.sort(key=lambda r: compare(r, base))
    del band[PARENTS:]


def parameters(rng, i, groups, base):
    # Always consume five uniforms. An invalid drawing still costs one try.
    level, index, a, b, depth = (rng.random() for _ in range(5))
    available = sorted(groups)
    key = available[-1] if i % 2 == 0 else available[int(level * len(available))]
    choices = groups[key]
    parent = choices[int(index * len(choices))]
    width = WIDTHS[int(a * len(WIDTHS))]
    axial = AXIAL[int(b * len(AXIAL))]
    gap = (100 * parent.total - c.BUDGET * base.total) / (100 * 12011)
    target = min(112 + int(192 * depth), round(gap) + 22 + int(94 * depth))
    return parent, width, axial, target


def winner(rows):
    pool = [r for r in rows if r["result"] == "eligible"]
    if not pool:
        return None
    return min(pool, key=lambda r: (-r["proxy"]["score_A2"], r["pair_mDa"], r["id"]))


def summary(rows):
    return dict(sorted(Counter(row["result"] for row in rows).items()))


def generate(arm, seed, *, attempts=ATTEMPTS):
    if arm not in ARMS or seed not in SEEDS or not 1 <= attempts <= ATTEMPTS:
        raise ValueError("Invalid search")
    driver, body = c.stock()
    d = c.mass(driver.atoms)
    stats, field = shares(body)
    base = State(-1, d + c.mass(body.base.atoms), stats["score_A2"], field)
    coords = body.xyz[body.sites, :2] - body.center[:2]
    fixed = {}
    groups = defaultdict(list)
    put(groups, base, base)
    rng = random.Random(seed)
    rows = []
    seen = set()
    for i in range(attempts):
        parent, width, axial, target = parameters(rng, i, groups, base)
        row = dict(id=i, parent=parent.id, width=width, axial=axial, target=target)
        rows.append(row)
        missing = parent.field < 0
        if arm == "fixed":
            if (width, axial) not in fixed:
                fixed[width, axial] = smooth(field, width, axial)
            rank = fixed[width, axial]
        else:
            rank = smooth(parent.field, width, axial)
        add = balance(coords, missing, rank, target)
        old = body.sites[missing]
        row["requested"] = body.sites[add].tolist()
        try:
            ids = project(body, old, body.sites[add])
            row["new"] = np.setdiff1d(ids, old, assume_unique=True).tolist()
            key = c.stamp(ids)
            row["carbon_sha256"] = key
            if not row["new"]:
                raise c.Rejected("no change")
            if key in seen:
                raise c.Rejected("duplicate")
            seen.add(key)
            cut = body.build(ids)
            total = d + c.mass(cut.part.atoms)
            row["pair_mDa"] = total
            if total >= parent.total:
                raise c.Rejected("no mass gain")
        except c.Rejected as err:
            row["result"] = str(err)
            continue
        try:
            solution, distribution = shares(body, cut)
        except ValueError as err:
            row.update(result="solver error", error=str(err))
            continue
        if not np.array_equal(body.sites[distribution < 0], ids):
            raise ValueError("Wrong active carbon sites")
        row["proxy"] = solution
        if c.eligible(total, base.total):
            row["result"] = "eligible"
        else:
            row["result"] = "intermediate"
            put(groups, State(i, total, solution["score_A2"], distribution), base)
    return rows


def lineage(rows, choice):
    """Recover the edit sequence. A terminal drawing may never be an ancestor."""
    ids = set()
    path = []
    index = choice
    while index != -1:
        if not 0 <= index < len(rows) or rows[index]["id"] != index:
            raise ValueError("Missing proposal")
        r = rows[index]
        if r["parent"] >= index or r["result"] != (
            "eligible" if index == choice else "intermediate"
        ):
            raise ValueError("Invalid ancestor")
        if ids.intersection(r["new"]) or not r["new"] or len(set(r["new"])) != len(r["new"]):
            raise ValueError("Repeated deletion")
        ids.update(r["new"])
        path.append(index)
        index = r["parent"]
    if not path or c.stamp(sorted(ids)) != rows[choice]["carbon_sha256"]:
        raise ValueError("Wrong deletion history")
    return list(reversed(path)), np.array(sorted(ids), int)


def describe(row, path, ids):
    driver, body = c.stock()
    cut = body.build(ids)
    checked = c.describe(driver, cut.part)
    response = v.screen(cut.part)
    if (
        row["proxy"] != response
        or row["carbon_sha256"] != c.stamp(ids)
        or row["pair_mDa"] != checked["pair_mDa"]
        or not c.eligible(checked["pair_mDa"], c.mass(driver.atoms) + c.mass(body.base.atoms))
    ):
        raise ValueError("Changed finalist")
    return dict(
        path=path,
        removed_carbon_ids=ids.tolist(),
        carbon_sha256=c.stamp(ids),
        **checked,
        proxy=response,
        new_caps=len(cut.caps),
        removed_sites=len(cut.removed),
        checks={k: round(v, 8) if type(v) is float else v for k, v in cut.checks.items()},
    )


def recover(doc, arm, seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unknown condition")
    q = doc["searches"][arm][str(seed)]["choice"]
    if q is None:
        raise ValueError("No eligible body")
    ids = np.array(q["removed_carbon_ids"])
    if describe(q, q["path"], ids) != q:
        raise ValueError("Different selection")
    driver, body = c.stock()
    return driver, body.build(ids).part
