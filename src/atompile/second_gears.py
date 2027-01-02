"""Rebuild a second split from its parent, then study nominations and forces separately."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import second_ballot as contest
from . import split_gears as old

prior, light = old.prior, old.light
s = contest.e
e, joined, recipe = s.e, prior.joined, prior.recipe
NAME = "second-gears"
ROOT = joined.root(NAME)
PLANS = dict(
    rules="rules-second-split",
    protocol="rules-split-drive",
    source="rules-evolving-paths",
    recipe="cut-recipe",
    fixture="trim-service-plan",
    wheels="four-cuts-list",
    library="restored-paths-list",
    parents="split-paths",
    menus="second-split-menus",
    search="second-split-search",
    questions="second-ballot-prompts",
    votes="second-ballot",
    controls="second-ballot-controls",
    forces="second-split",
    earlier="split-drive",
    drive="second-drive",
)
BRANCHES = tuple(s.groups())
KEY = old.KEY
INITIAL = {7: 404, 10: 899, 14: 940}
BASE = sum(INITIAL.values())
MAX = BASE + len(BRANCHES) * s.DEPTH * s.COUNT
RUN = old.RUN
loads = old.loads


def sizes(visits, stages, finalists, nominees):
    if (
        any(type(n) is not int for n in (visits, stages, finalists, nominees))
        or not BASE <= visits <= MAX
        or not 3 <= stages <= 3 * (s.DEPTH + 1)
        or not 3 <= finalists <= 3 * s.KEEP
        or not 3 <= nominees <= min(18, finalists + 3)
    ):
        raise ValueError("Unexpected second split dimensions")
    return dict(
        plans=dict(settings=len(PLANS)),
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        paths=dict(geometry=97),
        parents=dict(geometry=1),
        edits=dict(geometry=visits),
        wheels=dict(geometry=visits),
        stages=dict(search=stages),
        springs=dict(search=visits),
        cases=dict(search=finalists),
        forecasts=dict(search=finalists * len(contest.MODELS) * 8),
        tickets=dict(search=3 * len(contest.METHODS)),
        holds=dict(middle=nominees),
        loads=dict(middle=8 * nominees),
        starts={RUN: 128},
        trials={RUN: 128},
        signals={RUN: 128},
        intervals={RUN: 384},
        matched={RUN: 64},
    )


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a trusted Second Gears manifest")
    db = joined.Snapshot(root, sha256=sha256)
    n = db.counts
    if n != sizes(
        n.get("edits", {}).get("geometry"),
        n.get("stages", {}).get("search"),
        n.get("cases", {}).get("search"),
        n.get("holds", {}).get("middle"),
    ):
        raise ValueError("Unexpected table sizes")
    return db


def parents(old):
    for root in (s.START,):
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
            margin=row["margin"],
            ancestor=row["ancestor"],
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
        for method in contest.METHODS:
            k = doc["tickets"][scene][method]
            choice = doc["jobs"][k]
            depth, j = choice["visit"]
            yield dict(
                root=root,
                loss=loss,
                method=method,
                drawing=k,
                generation=depth,
                turn=j,
                carbon_sha256=choice["carbon_sha256"],
            )


def cases(plan):
    """One row per ballot candidate. Input indices identify rounded duplicates."""
    panel = plan["panel"]
    for row, i in zip(panel["cases"], panel["index"], strict=True):
        yield dict(
            drawing=row["name"],
            carbon_sha256=row["carbon_sha256"],
            loss=row["loss"],
            generation=row["visit"][0],
            turn=row["visit"][1],
            ancestor=row["ancestor"],
            margin=row["margin"],
            input_index=i,
            **row["inputs"],
        )


def forecasts(vote):
    """Only the published predictions. Recover ranks at matched mass."""
    f = vote["forecasts"]
    for method in contest.MODELS:
        by_name = {
            name: (g, i + 1)
            for g, order in vote["orders"].items()
            for i, name in enumerate(order[method])
        }
        for name, p in zip(f["names"], f["probabilities"][method], strict=True):
            group, rank = by_name[name]
            for sign, q in zip(f["signs"], p, strict=True):
                if type(q) is not float or not 0 <= q <= 1:
                    raise ValueError("Invalid pass probability")
                yield dict(
                    drawing=name, group=group, method=method, rank=rank, sign=sign, probability=q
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
            expected = s.s.formula(1)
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
        """Recover the parent or a drawing by the first 12 digits of its carbon hash."""
        if name in self.starts:
            return self.build(name, s.LOSSES[0], self.starts[name]["carbon_sha256"])
        if type(name) is not str or len(name) != 19 or not name.startswith("second-"):
            raise ValueError("Expected a named wheel")
        hits = {
            key: (root, loss)
            for (root, loss), d in self.histories.items()
            for key in d
            if key[:12] == name[7:]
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
    if len(covered) != 525 or tuple(v["root"] for v in rows) != (s.START,):
        raise ValueError("Unexpected exchange stock or parent order")
    starts = {v["root"]: v for v in rows}
    for r in rows:
        s.geometry(r)
        if (
            len(r["removed"]) != len(stock.base) + 25
            or e.cut.edge.stamp(r["removed"]) != r["carbon_sha256"]
            or not rules.witness(r["removed"])
            or not joined.valid(r["follower"])
        ):
            raise ValueError("Wrong starting sites")
    histories = {k: {} for k in BRANCHES}
    seen = set()
    last = -1
    count = 0
    depth = turn = 0
    for row in edits_:
        root, loss = row["root"], row["loss"]
        s.formula(loss)
        group = root, loss
        pos = BRANCHES.index(group)
        if pos != last:
            if pos != last + 1 or (
                last >= 0 and (depth == 0 and turn != INITIAL[BRANCHES[last][1]])
            ):
                raise ValueError("Missing or unordered search")
            start = starts[root]
            depths = {start["carbon_sha256"]: -1}
            known = {start["carbon_sha256"]: frozenset(start["removed"])}
            depth = turn = 0
            last = pos
        g = row["generation"]
        if g != depth:
            if g != depth + 1 or turn == 0 or (depth == 0 and turn != INITIAL[loss]):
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
            or turn >= (s.COUNT if g else INITIAL[loss])
            or key in known
            or key in seen
            or set(row) != set(s.FIELDS) | set(KEY)
        ):
            raise ValueError("Repeated or unreachable exchange")
        s.geometry(row)
        after = s.change(rules, known[parent], row, loss, not g)
        seen.add(key)
        histories[group][key] = row
        depths[key] = g
        known[key] = after
        turn += 1
        count += 1
    if (
        last != len(BRANCHES) - 1
        or (depth == 0 and turn != INITIAL[BRANCHES[last][1]])
        or not BASE <= count == len(seen) <= MAX
    ):
        raise ValueError("Incomplete second split history")
    return Library(stock, starts, histories)


def index(lab):
    """One fingerprint of all atoms and bonds per distinct carbon layout."""
    seen = set()
    rows = []
    for (root, loss), branch in lab.histories.items():
        for key, v in branch.items():
            _, wheel = lab.build(root, loss, key)
            signature = wheel.signature()
            if signature in seen:
                raise ValueError("Different edits produced the same wheel")
            seen.add(signature)
            rows.append(
                dict(
                    carbon_sha256=key,
                    follower_sha256=signature,
                    loss=loss,
                    mass_mDa=s.formula(loss)[-1],
                    atoms=len(wheel.numbers),
                    bonds=len(wheel.bonds),
                    caps=v["caps"],
                    center_change_A=v["center_change_A"],
                    root=root,
                    generation=v["generation"],
                    turn=v["turn"],
                    visits=1,
                )
            )
    yield from sorted(rows, key=lambda r: r["carbon_sha256"])


def role(name):
    return "reference" if name == s.START else "descendant"


def library(db):
    """Use the five geometry tables alone. Coordinates are in angstroms."""
    rows = joined.rows
    (cut,) = rows(db, "cuts", "geometry")
    if cut["sha256"] != recipe.PIN:
        raise ValueError("Different stock recipe")
    stock = recipe.from_tables(db, recipe.parse(cut["content"].encode()))
    return factory(stock, *(rows(db, k, "geometry") for k in ("paths", "parents", "edits")))


def installed(lab, drawings):
    if s.START not in drawings or len([k for k in drawings if k.startswith("second-")]) != 1:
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
    return old.Installed({k: dict(**item, selected=True) for k, item in drawings.items()}, parts)


def driven(db):
    """Rebuild the tested pairs for release or a new native integration."""
    d, h = joined.documents(db, PLANS)
    from . import second_replay

    second_replay.require(d, h)
    panel = second_replay.motion.panel(second_replay.nominees(d), d["forces"], s.START)
    if panel != d["drive"]["panel"] or {s.START, *panel["measure"]} != set(d["drive"]["drawings"]):
        raise ValueError("Changed launch panel")
    return installed(library(db), d["drive"]["drawings"])


def replay(db):
    from . import second_replay

    return second_replay.run(db)
