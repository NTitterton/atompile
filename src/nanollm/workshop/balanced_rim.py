"""Make a small H16 gear and test a bound on the *total* change in mass center.

Use the 963 indices for edit identity throughout, even when changing teeth.
Positions, neighbors, caps, centers and compliance always use the 975 drawing.
"""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import balanced_rim as results
from atompile import five_chains as five
from atompile import reinforce as growth
from atompile.fetch import digest

from . import patches as p
from . import small_rim as d

c = d.c
SPEC = Path("configs/balanced-rim.json")
PIN = "4df7790bf758c96d729ee46ff001f4f5492f6eb8897e46c6928ddbefcbf2a1a7"
SUBSETS = Path("reports/five-chains.json")
CUTS = Path("reports/balanced-rim-cuts.json.gz")
PLAN = Path("reports/balanced-rim-plan.json")
LOADS = Path("reports/balanced-rim-loads.json")
TRACES = Path("reports/balanced-rim-loads.json.gz")
AUDIT = Path("reports/balanced-rim-audit.json")
RESULT = Path("reports/balanced-rim.json")
LIMIT = 12_000_000


def checked(path, sha):
    if path.is_symlink() or digest(path) != sha:
        raise ValueError("Changed balance report or source")
    return d.read(path)


@lru_cache(maxsize=1)
def settings():
    cfg = checked(SPEC, PIN)
    if any(Path(k).is_symlink() or digest(Path(k)) != sha for k, sha in cfg["inputs"].items()):
        raise ValueError("Changed geometry, solver or rules")
    ref = d.settings()
    smallest = ref["minimum_masks"]
    choices = d.read(d.CAD)["rotors"]["H16"]
    pick = min((r["mass_mDa"], r["mask"]) for r in choices if r["mask"] in smallest)
    if (
        pick[1] != cfg["follower"]
        or cfg["driver"] != ref["driver_mask"]
        or cfg["diameter_A"] != ref["diameter_A"]
        or cfg["maximum_shift_A"] != c.MAX_DRIFT
        or d.read(d.f.DRAWINGS)["drawings"]["reference"]["mass_mDa"] != cfg["reference_pair_mDa"]
    ):
        raise ValueError("Changed size or mass reference")
    return cfg


def center(part):
    return c.carve.centered(part.atoms)[1][:2]


def distance(a, b):
    return float(np.linalg.norm(a - b))


def separated(paths, maximum, graph):
    """Closed neighborhoods must be disjoint within each cut."""
    sites = {k: set(k).union(*(graph[i] for i in k)) for k in paths}
    for n in range(1, maximum + 1):
        for group in combinations(paths, n):
            if all(sites[a].isdisjoint(sites[b]) for a, b in combinations(group, 2)):
                yield group


class Stock:
    def __init__(self):
        cfg = settings()
        self.reference = d.rows.variant("H16", d.settings()["reference_mask"])
        self.original = center(d.rows.material("H16")[0])
        self.shape = d.rows.variant("H16", cfg["follower"])
        self.driver = d.rows.variant("S8", cfg["driver"]).part
        self.body = c.Body(self.shape.part)
        d.verify_common(self.reference, self.shape, self.body)
        self.tooth = distance(self.body.center[:2], self.original)
        if self.tooth > c.MAX_DRIFT or round(2 * self.shape.part.radius, 8) != cfg["diameter_A"]:
            raise ValueError("Bad tooth profile")
        data = d.read(SUBSETS)
        self.chains = list(data["chains"].values())
        self.start = data["finalists"][data["masks"]["-----"]]["body"]
        self.full = np.array(
            data["finalists"][data["masks"][cfg["baseline"]]]["body"]["body_carbons"]
        )
        if not np.array_equal(
            self.full, five.subset(self.start, self.chains, "ABCDE")["body_carbons"]
        ):
            raise ValueError("Unexpected full restoration")
        self.counts = p.composition(self.make(self.full).part)
        self.paths = p.removable(self.full)
        self.moves = p.choices(self.full)

    def make(self, ids):
        where = d.in_part(self.shape, d.to_original(self.reference, ids))
        return self.body.build(where)

    def variants(self):
        for mask in five.masks():
            yield dict(mask=mask)
        for move in self.moves:
            yield dict(cut=[list(move.remove)], fill=list(move.fill))
        for group in separated(self.paths, settings()["maximum_chains"], p.graph()):
            yield dict(cut=[list(k) for k in group], fill=[])

    def apply(self, request):
        """Return reference indices and expected C, H and C-C counts."""
        if "mask" in request:
            mask = request["mask"]
            row = five.subset(self.start, self.chains, mask)
            n = sum(len(chain) for k, chain in zip(mask, self.chains, strict=True) if k == "-")
            m = mask.count("-")
            ids = np.asarray(row["body_carbons"])
        else:
            cut = [tuple(path) for path in request["cut"]]
            if request["fill"]:
                move = p.Exchange(cut[0], tuple(request["fill"]))
                if len(cut) != 1 or move not in self.moves:
                    raise ValueError("Unknown exchange")
                ids = move.indices(self.full)
                n = m = 0
            else:
                m = len(cut)
                if (
                    not 1 <= m <= settings()["maximum_chains"]
                    or any(k not in self.paths for k in cut)
                    or tuple(cut) not in separated(cut, m, p.graph())
                ):
                    raise ValueError("Invalid cut set")
                n = sum(map(len, cut))
                ids = np.sort(np.concatenate([self.full, *cut]))
        counts = [k - v for k, v in zip(self.counts, (n, 2 * m, 2 * n - m), strict=True)]
        return ids, counts

    def reverse(self, request, ids):
        if "mask" in request:
            return
        cut = [tuple(k) for k in request["cut"]]
        if request["fill"]:
            back = p.Exchange(tuple(request["fill"]), cut[0])
            if back not in p.choices(ids) or not np.array_equal(back.indices(ids), self.full):
                raise ValueError("Irreversible exchange")
        else:
            gaps = set(p.openings(ids))
            if any(path not in gaps for path in cut) or set(ids).difference(*cut) != set(self.full):
                raise ValueError("Irreversible cut")

    def geometry(self, request):
        ids, counts = self.apply(request)
        result = dict(**request, carbon_sha256=c.stamp(ids))
        try:
            v = self.make(ids)
        except c.Rejected as ex:
            return dict(**result, excluded=str(ex)), None
        xy = center(v.part)
        drift = distance(xy, self.original)
        if drift > c.MAX_DRIFT:
            return dict(**result, excluded="combined", combined_A=round(drift, 12)), None
        self.reverse(request, ids)
        part = v.part
        if (
            list(p.composition(part)) != counts
            or c.mass(part.atoms) != 12011 * counts[0] + 1008 * counts[1]
            or d.outside(part, 32) != d.outside(self.shape.part, 32)
            or part.radius != self.shape.part.radius
        ):
            raise ValueError("Unexpected composition or outer rim")
        shaft = float(np.linalg.norm(xy))
        result["drawing"] = dict(
            composition=counts,
            mass_mDa=c.mass(self.driver.atoms) + c.mass(part.atoms),
            follower=d.f.signature(part),
            atoms=len(part.atoms),
            shaft_A=round(shaft, 12),
            near_shaft=shaft <= c.MAX_DRIFT,
            combined_A=round(drift, 12),
            interior_A=round(v.checks["center_change_angstrom"], 12),
        )
        return result, part


@lru_cache(maxsize=1)
def stock():
    return Stock()


def trial(request):
    result, part = stock().geometry(request)
    if part is not None:
        info = result["drawing"]
        try:
            info.update(spring_A2=p.spring.screen(part)["score_A2"], error=None)
        except ValueError as ex:
            if str(ex) not in growth.PERMITTED:
                raise
            info.update(spring_A2=None, error=str(ex))
    return result


def header(rows):
    base = stock()
    if len({c.encode(req) for req in base.variants()}) != len(rows):
        raise ValueError("Different edit count")
    for req, row in zip(base.variants(), rows, strict=True):
        if any(row.get(k) != v for k, v in req.items()):
            raise ValueError("Missing or reordered operation")
    return dict(
        version="balanced-rim-plan-1",
        rules=PIN,
        algorithm=digest(Path(__file__)),
        analysis=digest(Path(results.__file__)),
        subsets=digest(Path(five.__file__)),
        changes=digest(Path(growth.__file__)),
        edits=growth.fingerprint(rows),
        tooth_A=round(base.tooth, 12),
        removable=len(base.paths),
        exchanges=len(base.moves),
        diameter_A=base.shape.part.radius * 2,
        driver=d.f.signature(base.driver),
        **results.select(rows),
    )


def plan(workers):
    if settings()["follower"] not in d.minimum()["minimum"]:
        raise ValueError("Diameter not verified")
    requests = list(stock().variants())
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for row in pool.map(trial, requests, chunksize=8):
            rows.append(row)
            if len(rows) % 128 == 0 or len(rows) == len(requests):
                print("evaluated", len(rows), "of", len(requests), flush=True)
    return header(rows), rows


def restore(pin):
    q = checked(PLAN, pin)
    if CUTS.is_symlink() or CUTS.stat().st_size > LIMIT:
        raise ValueError("Unexpected inventory")
    with gzip.open(CUTS, "rb") as stream:
        raw = stream.read(LIMIT + 1)
    if (
        len(raw) > LIMIT
        or c.encode(rows := json.loads(raw)) != raw
        or c.encode(header(rows)) != c.encode(q)
    ):
        raise ValueError("Inconsistent inventory")
    fleet = {}
    for row, op in zip(rows, stock().variants(), strict=True):
        uid = row["carbon_sha256"]
        if uid not in q["finalists"]:
            continue
        expected, part = stock().geometry(op)
        actual = {k: v for k, v in row["drawing"].items() if k not in ("spring_A2", "error")}
        if (
            part is None
            or expected["carbon_sha256"] != uid
            or c.encode(actual) != c.encode(expected["drawing"])
        ):
            raise ValueError("Changed finalist")
        fleet[uid] = part
    if set(fleet) != set(q["finalists"]) or len({d.f.signature(k) for k in fleet.values()}) != len(
        fleet
    ):
        raise ValueError("Missing or repeated drawing")
    return q, fleet
