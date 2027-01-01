"""Trace each Split Paths drawing across mass, applied torque and launch tests.

Only the geometry tables are required to follow an edit and recover both
wheels. A visit identifies a location in the search. The carbon hash identifies
the same physical drawing across locations and repeated nominations.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from . import carbon_lineages as prior
from . import light_machines as light
from . import split_window as window

shaft = light.shaft

s = window.split
e, joined, recipe = s.e, prior.joined, prior.recipe
NAME = "split-gears"
ROOT = joined.root(NAME)
PLANS = dict(
    rules="rules-split-paths",
    protocol="rules-split-drive",
    neighbors="rules-split-window",
    source="rules-evolving-paths",
    recipe="cut-recipe",
    fixture="trim-service-plan",
    wheels="four-cuts-list",
    cuts="all-cuts",
    library="restored-paths-list",
    parents="evolving-paths",
    menus="split-menus",
    search="split-search",
    forces="split-paths",
    window="split-window",
    control="light-drive-evolved-choice",
    earlier="light-drive-evolved",
    drive="split-drive",
)
BRANCHES = tuple(s.groups())
KEY = ("root", "loss", "generation", "turn")
STAGES = len(BRANCHES) * (s.DEPTH + 1)
COUNT = 4760
DISTINCT = 3864
ATTEMPTS = dict(low=5, middle=22, high=5)
RUN = "confirmation"


def sizes(wheels):
    if type(wheels) is not int or not 2 <= wheels <= 1 + len(s.STARTS):
        raise ValueError("Different number of launch nominees")
    n = wheels * 64
    return dict(
        plans=dict(settings=len(PLANS)),
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        paths=dict(geometry=97),
        parents=dict(geometry=4),
        edits=dict(geometry=COUNT),
        wheels=dict(geometry=DISTINCT),
        stages=dict(search=STAGES),
        springs=dict(search=COUNT),
        tickets=dict(search=36),
        holds=dict(ATTEMPTS),
        loads={k: 8 * v for k, v in ATTEMPTS.items()},
        starts={RUN: n},
        trials={RUN: n},
        signals={RUN: n},
        intervals={RUN: n * 3},
        matched={RUN: n // 2},
    )


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a trusted Split Gears manifest")
    db = joined.Snapshot(root, sha256=sha256)
    n = db.counts.get("starts", {}).get(RUN)
    if type(n) is not int or db.counts != sizes(n // 64):
        raise ValueError("Unexpected table sizes")
    return db


def parents(old):
    for root in s.STARTS:
        q = old["drawings"][root]
        yield dict(
            root=root,
            **{
                k: q[k] for k in ("removed", "carbon_sha256", "follower", "caps", "center_change_A")
            },
        )


def occurrences(raw):
    for root, loss in BRANCHES:
        for stage in raw[s.key(root, loss)]:
            for j, row in enumerate(stage["rows"]):
                key = dict(root=root, loss=loss, generation=stage["round"], turn=j)
                yield key, row


def edits(raw):
    for key, row in occurrences(raw):
        yield dict(**key, **s.identity(row))


def springs(raw):
    for key, row in occurrences(raw):
        yield dict(
            **key,
            carbon_sha256=row["carbon_sha256"],
            k_A2=row["k_A2"],
            parent_margin=row["margin"]["parent"],
            reference_margin=row["margin"]["reference"],
            **{k: row.get(k) for k in ("rank", "stream", "estimate", "lower")},
        )


def stages(raw):
    for root, loss in BRANCHES:
        for stage in raw[s.key(root, loss)]:
            yield dict(
                root=root,
                loss=loss,
                generation=stage["round"],
                count=len(stage["rows"]),
                menus_json=s.encode(stage["menus"]).decode(),
            )


def tickets(doc):
    for root, loss in BRANCHES:
        scene = s.key(root, loss)
        for method in s.NOMINEES:
            k = doc["tickets"][scene][method]
            choice = doc["panels"][scene]["choices"][method]
            depth, j = choice["address"]
            yield dict(
                root=root,
                loss=loss,
                method=method,
                drawing=k,
                generation=depth,
                turn=j,
                carbon_sha256=choice["carbon_sha256"],
            )


def loads(outcomes):
    for name, r in sorted(outcomes.items()):
        for tag in window.TAGS:
            q = r["directions"][tag]
            yield dict(
                gear=name,
                sign=tag,
                mass_mDa=r["mass_mDa"],
                signed_pN_nm=q["load"],
                actual_pN_nm=q["actual_pN_nm"],
                estimate_mdeg=q["estimate_mdeg"],
                along_mdeg=q["along_mdeg"],
                status=q["status"],
                valid=q["valid"],
                returns=q["returns"],
                passed=q["passed"],
            )


@dataclass(frozen=True)
class Library:
    stock: recipe.Library
    starts: dict
    histories: dict

    def trace(self, root, loss, carbon_sha256):
        """Return the ordered chain exchanges, including the initial split."""
        s.formula(loss)
        if (root, loss) not in self.histories:
            raise ValueError("Unknown search")
        first = self.starts[root]["carbon_sha256"]
        history = self.histories[root, loss]
        path = []
        key = carbon_sha256
        while key != first:
            if key not in history or len(path) > s.DEPTH:
                raise ValueError("Drawing not reachable on this branch")
            path.append(history[key])
            key = path[-1]["parent"]
        return tuple(reversed(path))

    def removed(self, root, loss, carbon_sha256):
        path = self.trace(root, loss, carbon_sha256)
        gone = set(self.starts[root]["removed"])
        for edit in path:
            gone.difference_update(edit["fill"])
            for chain in edit["remove"]:
                gone.update(chain)
        if e.cut.edge.stamp(sorted(gone)) != carbon_sha256:
            raise ValueError("Altered terminal carbon identity")
        return sorted(gone)

    def build(self, root, loss, carbon_sha256):
        """Rebuild the S8 driver and edited H16 follower in local coordinates."""
        gone = self.removed(root, loss, carbon_sha256)
        wheel, indices = recipe.parts.remove(self.stock.stock, np.asarray(gone, dtype=np.int64))
        key = self.starts[root]
        if carbon_sha256 == key["carbon_sha256"]:
            expected = (*prior.COMPOSITION, e.MASS)
            if wheel.signature() != key["follower"]:
                raise ValueError("Different parent wheel")
        else:
            key = self.histories[root, loss][carbon_sha256]
            expected = s.formula(loss)
        if (
            *prior.composition(wheel),
            wheel.mass_mDa + self.stock.driver.mass_mDa,
        ) != expected or len(wheel.numbers) - np.count_nonzero(indices >= 0) != key["caps"]:
            raise ValueError("Different formula, bonds or termination")
        return self.stock.driver, wheel

    def named(self, name):
        """Recover a control, starting wheel or any Split Paths nominee."""
        if name == window.CONTROL:
            return self.stock.driver, self.stock.follower(name)
        if name in self.starts:
            return self.build(name, 0, self.starts[name]["carbon_sha256"])
        if type(name) is not str or len(name) != 18 or not name.startswith("split-"):
            raise ValueError("Expected a named wheel")
        hits = {
            key: (root, loss)
            for (root, loss), d in self.histories.items()
            for key in d
            if key[:12] == name[6:]
        }
        if len(hits) != 1:
            raise ValueError("Missing or ambiguous carbon hash prefix")
        (key,) = hits
        return self.build(*hits[key], key)


def factory(stock, paths, parents_, edits_):
    """Apply every exchange without consulting the spring estimates or tests."""
    f = prior.repairs.factory(stock, paths)
    covered = frozenset(i for _, chain in f["chains"] for i in chain)
    rules = e.Stock(frozenset(stock.base), covered, prior.COMPOSITION, f, {})
    rows = list(parents_)
    if len(covered) != 525 or tuple(v["root"] for v in rows) != s.STARTS:
        raise ValueError("Unexpected exchange stock or parent order")
    starts = {v["root"]: v for v in rows}
    for r in rows:
        s.geometry(r)
        if (
            len(r["removed"]) != len(stock.base) + 24
            or e.cut.edge.stamp(r["removed"]) != r["carbon_sha256"]
            or not rules.witness(r["removed"])
            or not joined.valid(r["follower"])
        ):
            raise ValueError("Wrong starting sites")
    histories = {k: {} for k in BRANCHES}
    seen = {}
    last = -1
    count = 0
    depth = turn = 0
    for row in edits_:
        root, loss = row["root"], row["loss"]
        s.formula(loss)
        group = root, loss
        pos = BRANCHES.index(group)
        if pos != last:
            if pos != last + 1 or (last >= 0 and (depth != s.DEPTH or turn != s.COUNT)):
                raise ValueError("Missing or unordered search")
            start = starts[root]
            depths = {start["carbon_sha256"]: -1}
            known = {start["carbon_sha256"]: frozenset(start["removed"])}
            depth = turn = 0
            last = pos
        g = row["generation"]
        if g != depth:
            if g != depth + 1 or turn == 0 or (depth and turn != s.COUNT):
                raise ValueError("Changed generation order")
            depth = g
            turn = 0
        parent = row["parent"]
        key = row["carbon_sha256"]
        if (
            type(g) is not int
            or not 0 <= g <= s.DEPTH
            or type(row["turn"]) is not int
            or turn != row["turn"]
            or depths.get(parent) != g - 1
            or key in known
            or set(row) != set(s.FIELDS) | set(KEY)
        ):
            raise ValueError("Repeated or unreachable exchange")
        s.geometry(row)
        after = s.change(rules, known[parent], row, loss, not g)
        evidence_ = (loss, row["caps"], row["center_change_A"])
        if seen.setdefault(key, evidence_) != evidence_:
            raise ValueError("Inconsistent geometry across visits")
        histories[group][key] = row
        depths[key] = g
        known[key] = after
        turn += 1
        count += 1
    if (
        last != len(BRANCHES) - 1
        or depth != s.DEPTH
        or turn != s.COUNT
        or count != COUNT
        or len(seen) != DISTINCT
    ):
        raise ValueError("Incomplete split history")
    return Library(stock, starts, histories)


def index(lab):
    """Rebuild every visit. Publish one complete atom and bond fingerprint per physical wheel."""
    unique = {}
    seen = set()
    for (root, loss), branch in lab.histories.items():
        for key, v in branch.items():
            _, wheel = lab.build(root, loss, key)
            row = dict(
                carbon_sha256=key,
                follower_sha256=wheel.signature(),
                loss=loss,
                mass_mDa=s.formula(loss)[-1],
                atoms=len(wheel.numbers),
                bonds=len(wheel.bonds),
                caps=v["caps"],
                center_change_A=v["center_change_A"],
            )
            if key not in unique:
                if row["follower_sha256"] in seen:
                    raise ValueError("Different edits produced the same wheel")
                seen.add(row["follower_sha256"])
                unique[key] = dict(
                    **row, root=root, generation=v["generation"], turn=v["turn"], visits=0
                )
            result = unique[key]
            if any(result[k] != value for k, value in row.items()):
                raise ValueError("Shared visit produced a different wheel")
            result["visits"] += 1
    if len(unique) != DISTINCT or sum(v["visits"] for v in unique.values()) != COUNT:
        raise ValueError("Wrong number of distinct wheels")
    yield from (unique[k] for k in sorted(unique))


def role(name):
    if name == window.PARENT:
        return "reference"
    return "parent" if name in s.STARTS else "descendant"


def library(db):
    """Use the five geometry tables alone. Coordinates are in angstroms."""
    rows = joined.rows
    (cut,) = rows(db, "cuts", "geometry")
    if cut["sha256"] != recipe.PIN:
        raise ValueError("Different stock recipe")
    stock = recipe.from_tables(db, recipe.parse(cut["content"].encode()))
    return factory(stock, *(rows(db, k, "geometry") for k in ("paths", "parents", "edits")))


@dataclass(frozen=True)
class Installed:
    """Only the assemblies with motion data, compatible with light_archive.simulate."""

    cohort: dict
    parts: dict

    def pair(self, name):
        return self.parts[name]

    def release(self, start, trial):
        """Transform the local atom positions into the common seated pose."""
        if start["id"] != trial["id"]:
            raise ValueError("Different trial ID")
        name = start["drawing"]
        driver, wheel = self.pair(name)

        def body(x):
            return shaft.bodies.Body(
                x.numbers, x.xyz, x.bonds, (x.numbers == 6) & (np.hypot(*x.xyz[:, :2].T) <= 10)
            )

        state = json.loads(trial["release_json"])
        shaft.seat(state)
        return shaft.assembly({"S8": body(driver), name: body(wheel)}, start, state)


def installed(lab, drawings):
    if window.PARENT not in drawings or len([k for k in drawings if k.startswith("split-")]) != 1:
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
    return Installed({k: dict(**item, selected=True) for k, item in drawings.items()}, parts)


def driven(db):
    """Rebuild the tested pairs for release or a new native integration."""
    d, h = joined.documents(db, PLANS)
    from . import split_replay

    split_replay.require(d, h)
    panel = split_replay.motion.panel(d["search"], d["forces"], window.PARENT)
    if panel != d["drive"]["panel"] or {window.PARENT, *panel["measure"]} != set(
        d["drive"]["drawings"]
    ):
        raise ValueError("Changed launch panel")
    return installed(library(db), d["drive"]["drawings"])


def replay(db):
    from . import split_replay

    return split_replay.run(db)
