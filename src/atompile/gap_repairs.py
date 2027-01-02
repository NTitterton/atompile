"""Rebuild the two-carbon repairs, look up nominees and read their measured load responses."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import refill_ballot as contest
from . import second_gears as parent

prior, light = parent.prior, parent.light
s = contest.e
e, joined, recipe = parent.e, parent.joined, parent.recipe
NAME = "gap-repairs"
ROOT = joined.root(NAME)
PLANS = dict(
    rules="rules-two-atoms",
    protocol="rules-split-drive",
    source="rules-evolving-paths",
    recipe="cut-recipe",
    fixture="trim-service-plan",
    wheels="four-cuts-list",
    library="restored-paths-list",
    benchmark="split-paths",
    parents="second-split",
    previous="second-split-search",
    menus="two-atoms-menus",
    search="two-atoms-search",
    questions="refill-ballot-prompts",
    votes="refill-ballot",
    controls="refill-ballot-controls",
    forces="two-atoms",
)
RUN = parent.RUN
loads = parent.loads
forecasts = parent.forecasts
TOTAL = sum(n for _, n in s.TOTALS.values())
CASES = len(s.GROUPS) * s.KEEP
TICKETS = len(s.GROUPS) * len(contest.METHODS)
PRIOR = 3395


DRIVE = dict(earlier="split-drive", drive="refill-drive")
REFERENCE = s.s.START


def sizes(held, running):
    """A load failure and an untested wheel have different representations."""
    if type(held) is not int or not 34 <= held <= 46 or type(running) is not bool:
        raise ValueError("Wrong number of evaluated gap repairs")
    result = dict(
        plans=dict(settings=len(PLANS) + (len(DRIVE) if running else 0)),
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        paths=dict(geometry=97),
        parents=dict(geometry=2),
        edits=dict(geometry=TOTAL),
        wheels=dict(geometry=TOTAL),
        earlier=dict(geometry=PRIOR),
        springs=dict(search=TOTAL),
        cases=dict(search=CASES),
        forecasts=dict(search=CASES * len(contest.MODELS) * 8),
        tickets=dict(search=TICKETS),
        holds=dict(middle=held),
        loads=dict(middle=held * 8),
    )
    if running:
        result.update(
            starts={RUN: 128},
            trials={RUN: 128},
            signals={RUN: 128},
            intervals={RUN: 384},
            matched={RUN: 64},
        )
    return result


def layout(db):
    return {**PLANS, **(DRIVE if "starts" in db.counts else {})}


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a trusted Gap Repairs manifest")
    db = joined.Snapshot(root, sha256=sha256)
    n = db.counts
    if n != sizes(n.get("holds", {}).get("middle"), "starts" in n):
        raise ValueError("Unexpected table sizes")
    return db


def parents(benchmark, old):
    yield from parent.parents(benchmark)
    q = old["drawings"][s.START]
    yield dict(
        root=s.START,
        **{k: q[k] for k in ("removed", "carbon_sha256", "follower", "caps", "center_change_A")},
    )


def edits(menu):
    for group in s.GROUPS:
        for n, row in enumerate(menu["panels"][group]["accepted"]):
            yield dict(root=s.START, group=group, turn=n, **row)


def tickets(doc):
    for group in s.GROUPS:
        for method in contest.METHODS:
            name = doc["tickets"][group][method]
            row = doc["jobs"][name]
            yield dict(
                group=group,
                method=method,
                drawing=name,
                turn=row["visit"],
                carbon_sha256=row["carbon_sha256"],
            )


def cases(plan):
    panel = plan["panel"]
    for row, i in zip(panel["cases"], panel["index"], strict=True):
        yield dict(
            drawing=row["name"],
            carbon_sha256=row["carbon_sha256"],
            group=row["group"],
            turn=row["visit"],
            margin=row["margin"],
            input_index=i,
            **row["inputs"],
        )


def springs(data):
    for group in s.GROUPS:
        for i, r in enumerate(data[group]):
            yield dict(group=group, turn=i, **r)


def previous(raw, old):
    """Prior carbon hashes and the earlier force panel, without simulation targets."""
    known = {v["carbon_sha256"] for v in old["drawings"].values()}
    for site, row in parent.occurrences(raw):
        key = row["carbon_sha256"]
        yield dict(**site, carbon_sha256=key, measured=key in known)


@dataclass(frozen=True)
class Library:
    stock: recipe.Library
    starts: dict
    changes: dict
    rules: e.Stock

    def removed(self, name):
        """Use original H16 indices. The gap and the new cut are disjoint."""
        if name in self.starts:
            return list(self.starts[name]["removed"])
        if name not in self.changes:
            raise ValueError("Unknown repair")
        r = self.changes[name]
        base = self.starts[s.START]
        ids = sorted(set(base["removed"]).difference(r["fill"]).union(r["remove"]))
        if (
            r["parent"] != base["carbon_sha256"]
            or e.cut.edge.stamp(ids) != r["carbon_sha256"]
            or name != "refill-" + r["carbon_sha256"][:12]
        ):
            raise ValueError("Different gap or parent")
        return ids

    def named(self, name):
        ids = self.removed(name)
        part, positions = recipe.parts.remove(self.stock.stock, np.asarray(ids, dtype=np.int64))
        if name in self.starts:
            key = self.starts[name]
            if part.signature() != key["follower"]:
                raise ValueError("Changed reference")
            expected = s.s.s.formula(1) if name == REFERENCE else s.s.formula(10)
        else:
            key = self.changes[name]
            expected = s.formula(key["group"])
        if (
            *prior.composition(part),
            part.mass_mDa + self.stock.driver.mass_mDa,
        ) != expected or len(part.numbers) - np.count_nonzero(positions >= 0) != key["caps"]:
            raise ValueError("Different mass, structure or termination")
        return self.stock.driver, part


def factory(stock, paths, roots, earlier, steps):
    f = prior.repairs.factory(stock, paths)
    covered = frozenset(i for _, chain in f["chains"] for i in chain)
    rules = e.Stock(frozenset(stock.base), covered, prior.COMPOSITION, f, {})
    rows = list(roots)
    if tuple(r["root"] for r in rows) != (REFERENCE, s.START) or len(covered) != 525:
        raise ValueError("Different support library")
    starts = {r["root"]: r for r in rows}
    for row, n in zip(rows, (25, 35), strict=True):
        s.s.geometry(row)
        if (
            len(row["removed"]) != len(stock.base) + n
            or not rules.witness(row["removed"])
            or e.cut.edge.stamp(row["removed"]) != row["carbon_sha256"]
            or not joined.valid(row["follower"])
        ):
            raise ValueError("Wrong starting sites")
    known = set()
    seen = set()
    for row in earlier:
        key = row["carbon_sha256"]
        if (
            not joined.valid(key)
            or key in seen
            or type(row["measured"]) is not bool
            or (row["root"], row["loss"]) not in parent.BRANCHES
            or type(row["generation"]) is not int
            or not 0 <= row["generation"] <= s.s.DEPTH
            or type(row["turn"]) is not int
            or not 0
            <= row["turn"]
            < (s.s.COUNT if row["generation"] else parent.INITIAL[row["loss"]])
        ):
            raise ValueError("Unexpected earlier search record")
        seen.add(key)
        if row["measured"]:
            known.add(key)
    if len(seen) != PRIOR or len(known) != 13 or starts[s.START]["carbon_sha256"] not in known:
        raise ValueError("Missing earlier drawings")
    root = dict(root=starts[s.START], known=known, previous=seen)
    changes = {}
    items = iter(steps)
    for group in s.GROUPS:
        last = None
        for i in range(s.TOTALS[group][1]):
            row = next(items, None)
            if (
                row is None
                or row["root"] != s.START
                or row["group"] != group
                or type(row["turn"]) is not int
                or row["turn"] != i
            ):
                raise ValueError("Missing or reordered repair")
            s.change(rules, root, group, row)
            order = (row["remove"], row["fill"])
            name = "refill-" + row["carbon_sha256"][:12]
            if name in changes or (last is not None and order <= last):
                raise ValueError("Repeated or reordered drawing")
            changes[name] = row
            last = order
    if next(items, None) is not None:
        raise ValueError("Too many repairs")
    lab = Library(stock, starts, changes, rules)
    for name in starts:
        lab.named(name)
    return lab


def index(lab):
    """One record per edited wheel, in menu order."""
    seen = set()
    for name, row in lab.changes.items():
        driver, wheel = lab.named(name)
        signature = wheel.signature()
        if signature in seen:
            raise ValueError("Repeated geometry")
        seen.add(signature)
        yield dict(
            group=row["group"],
            turn=row["turn"],
            drawing=name,
            carbon_sha256=row["carbon_sha256"],
            follower_sha256=signature,
            atoms=len(wheel.numbers),
            bonds=len(wheel.bonds),
            mass_mDa=driver.mass_mDa + wheel.mass_mDa,
            caps=row["caps"],
            center_change_A=row["center_change_A"],
        )


def role(name):
    return "reference" if name == REFERENCE else "descendant"


def library(db):
    """Read only the six geometry tables. No spring scores or force labels are required."""
    rows = joined.rows
    (cut,) = rows(db, "cuts", "geometry")
    if cut["sha256"] != recipe.PIN:
        raise ValueError("Changed cut recipe")
    stock = recipe.from_tables(db, recipe.parse(cut["content"].encode()))
    return factory(
        stock, *(rows(db, k, "geometry") for k in ("paths", "parents", "earlier", "edits"))
    )


def installed(lab, drawings):
    if REFERENCE not in drawings or len([k for k in drawings if k.startswith("refill-")]) != 1:
        raise ValueError("Missing control or drive winner")
    parts = {}
    for k, item in drawings.items():
        driver, wheel = lab.named(k)
        if (
            item["name"] != k
            or item["follower"] != wheel.signature()
            or item["driver"] != driver.signature()
            or item["mass_mDa"] != wheel.mass_mDa + driver.mass_mDa
            or tuple(item["composition"]) != prior.composition(wheel)
            or not math.isclose(item["moment_Da_A2"], light.polar(wheel), rel_tol=1e-11)
        ):
            raise ValueError("Changed gear in motion")
        parts[k] = (driver, wheel)
    return parent.old.Installed(
        {k: dict(**item, selected=True) for k, item in drawings.items()}, parts
    )


def driven(db):
    """Read the reference and its qualified challenger, if this study has a motor trial."""
    from . import gap_replay

    d, h = joined.documents(db, layout(db))
    gap_replay.require(d, h)
    if "drive" not in d:
        raise ValueError("No eight-pass gear reached the motor")
    panel = gap_replay.motion.panel(gap_replay.nominees(d), d["forces"], REFERENCE)
    if panel != d["drive"]["panel"] or {REFERENCE, *panel["measure"]} != set(
        d["drive"]["drawings"]
    ):
        raise ValueError("Different motor panel")
    return installed(library(db), d["drive"]["drawings"])


def replay(db):
    from . import gap_replay

    return gap_replay.run(db)
