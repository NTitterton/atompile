"""Trace carbon exchange histories and reconstruct exact wheels from verified tables.

One occurrence belongs to a start and a search method. A carbon hash names
one physical drawing and can occur in several histories. Never separate
a drawing from its other visits, rotations or load signs when splitting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import balanced_cuts as old
from . import cut_recipe as recipe
from . import evolved_loads as trial
from . import load_tables as joined
from . import support_repairs as repairs

v, e = trial.vote, trial.e
t, p, c, q = v.t, v.p, v.c, v.q
NAME = "carbon-lineages"
DIRECTORY = joined.root(NAME)
PLANS = dict(
    rules="rules-evolving-paths",
    bridges="rules-two-bridges",
    recipe="cut-recipe",
    fixture="trim-service-plan",
    parent="trim-exchange",
    wheels="four-cuts-list",
    four="four-cuts",
    library="restored-paths-list",
    examples="sign-examples",
    fit="sign-fit",
    prompts="sign-tokens",
    predictions="sign-predictions",
    schedules="miss-orders",
    roots="evolving-roots",
    search="evolving-search",
    questions="evolving-questions",
    choices="evolving-choices",
    forces="evolving-paths",
)
STARTS, ARMS = e.STARTS, e.ARMS
BRANCHES = tuple((k, a) for k in STARTS for a in ARMS)
POOL = len(BRANCHES) * e.KEEP
OCCURRENCE = ("root", "arm", "generation", "turn")
EXCHANGE = ("parent", "rank", "remove", "fill", "carbon_sha256", "novel", "caps", "center_change_A")
COMPOSITION = (6589, 3506, 11425)


def sizes(n, menus, finalists, measured):
    if (
        any(type(k) is not int for k in (n, menus, finalists, measured))
        or not len(BRANCHES) * e.BUDGET <= n <= len(BRANCHES) * e.ROUNDS * e.BUDGET
        or not len(BRANCHES) <= menus <= len(BRANCHES) * (1 + (e.ROUNDS - 1) * e.WIDTH)
        or not e.KEEP <= finalists <= POOL
        or not 1 <= measured <= min(24, finalists)
    ):
        raise ValueError("Inconsistent exchange counts")
    return dict(
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        paths=dict(geometry=97),
        edits=dict(geometry=n),
        springs=dict(search=n),
        menus=dict(search=menus),
        pool=dict(search=POOL),
        inputs=dict(test=finalists),
        questions={role: finalists * len(p.SHIFTS) for role in old.ROLES},
        readouts=dict(test=c.TOTAL // (2 * p.COLS), finalists=t.TOTAL // (2 * p.COLS)),
        forecasts=dict(
            forecaster=finalists * len(v.m.FORECASTS), inspector=finalists * len(v.m.TRAINED)
        ),
        tickets=dict(test=len(STARTS) * len(e.METHODS)),
        trials=dict(test=measured),
        loads=dict(test=measured * p.COLS),
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a trusted Carbon Lineages manifest")
    db = joined.Snapshot(root, sha256=sha256)
    counts = db.counts
    try:
        expected = sizes(
            counts["edits"]["geometry"],
            counts["menus"]["search"],
            counts["inputs"]["test"],
            counts["trials"]["test"],
        )
    except KeyError as exc:
        raise ValueError("Missing lineage table") from exc
    if counts != expected:
        raise ValueError("Changed history size")
    return db


def occurrences(data):
    for root, arm in BRANCHES:
        for group in data[root][arm]:
            for j, row in enumerate(group["children"]):
                key = dict(root=root, arm=arm, generation=group["round"], turn=j)
                yield key, row


def edits(data):
    for key, row in occurrences(data):
        yield dict(**key, **{k: row[k] for k in EXCHANGE})


def springs(data):
    for key, row in occurrences(data):
        prior = row["estimate"]
        yield dict(
            **key,
            carbon_sha256=row["carbon_sha256"],
            lower=None if prior is None else prior["lower"],
            expected=None if prior is None else prior["margin"],
            k_A2=row["k_A2"],
            margin=row["margin"],
        )


def menus(data):
    for root, arm in BRANCHES:
        for group in data[root][arm]:
            for j, menu in enumerate(group["menus"]):
                reasons = sorted(menu["skipped"])
                yield dict(
                    root=root,
                    arm=arm,
                    generation=group["round"],
                    order=j,
                    **{k: x for k, x in menu.items() if k != "skipped"},
                    reasons=reasons,
                    counts=[menu["skipped"][k] for k in reasons],
                )


def composition(wheel):
    z = wheel.numbers
    a, b = wheel.bonds.T
    return (int((z == 6).sum()), int((z == 1).sum()), int(((z[a] == 6) & (z[b] == 6)).sum()))


@dataclass(frozen=True)
class Lineages:
    stock: recipe.Library
    start: dict
    histories: dict

    def trace(self, root, arm, carbon_sha256):
        """Return the actual ordered exchanges from this start through this visit."""
        if (root, arm) not in self.histories:
            raise ValueError("Unknown start or search method")
        route = []
        current = carbon_sha256
        branch = self.histories[root, arm]
        while current != self.start[root]:
            if current not in branch or len(route) >= e.ROUNDS:
                raise ValueError("Drawing not reached on this branch")
            row = branch[current]
            route.append(row)
            current = row["parent"]
        return tuple(reversed(route))

    def removed(self, root, arm, carbon_sha256):
        gone = set(self.stock.removed(root))
        for row in self.trace(root, arm, carbon_sha256):
            gone.difference_update(row["fill"])
            gone.update(row["remove"])
        if e.cut.edge.stamp(sorted(gone)) != carbon_sha256:
            raise ValueError("Different terminal carbon list")
        return sorted(gone)

    def build(self, root, arm, carbon_sha256):
        """Return driver and follower with bonds in independent local coordinate frames."""
        gone = self.removed(root, arm, carbon_sha256)
        wheel, remap = recipe.parts.remove(self.stock.stock, np.asarray(gone, dtype=np.int64))
        path = self.trace(root, arm, carbon_sha256)
        if (
            wheel.mass_mDa + self.stock.driver.mass_mDa != e.MASS
            or composition(wheel) != COMPOSITION
            or (path and len(wheel.numbers) - np.count_nonzero(remap >= 0) != path[-1]["caps"])
            or (not path and wheel.signature() != self.stock.references[root])
        ):
            raise ValueError("Changed carbon or hydrogen count, bonds, termination or mass")
        return self.stock.driver, wheel


def factory(stock, paths, rows):
    """Validate identities, traversal order, equal exchanges and new sites without spring data."""
    f = repairs.factory(stock, paths)
    original = frozenset(stock.base)
    covered = frozenset(site for _, items in f["chains"] for site in items)
    if len(covered) != 525:
        raise ValueError("Different original edit sites")
    rules = e.Stock(original, covered, COMPOSITION, f, {})
    start = {k: e.cut.edge.stamp(stock.removed(k)) for k in STARTS}
    histories = {k: {} for k in BRANCHES}
    occupied = {}
    prior = -1
    depth = turn = 0
    for row in rows:
        root, arm = row["root"], row["arm"]
        group = (root, arm)
        position = BRANCHES.index(group)
        if position != prior:
            if position != prior + 1:
                raise ValueError("Nonconsecutive histories")
            occupied = {start[root]: frozenset(stock.removed(root))}
            depth = turn = 0
            prior = position
        generation = row["generation"]
        if generation != depth:
            if generation != depth + 1 or not 1 <= generation <= e.ROUNDS:
                raise ValueError("Out of order generation")
            depth, turn = generation, 0
        branch = histories[group]
        parent = row["parent"]
        name = row["carbon_sha256"]
        if (
            type(generation) is not int
            or generation < 1
            or type(row["turn"]) is not int
            or turn != row["turn"]
            or turn >= e.BUDGET
            or (generation == 1 and parent != start[root])
            or (
                generation > 1
                and (parent not in branch or branch[parent]["generation"] != generation - 1)
            )
            or name in branch
            or name == start[root]
            or not 0 <= row["center_change_A"] <= 0.05
            or type(row["caps"]) is not int
            or row["caps"] <= 0
        ):
            raise ValueError("Broken exchange history")
        after = e.step(rules, occupied[parent], row["remove"], row["fill"])
        if (
            name != e.cut.edge.stamp(sorted(after))
            or row["novel"] != rules.witness(after)
            or occupied.setdefault(name, after) != after
        ):
            raise ValueError("Changed sites, witness or carbon identity")
        branch[name] = row
        turn += 1
    if not all(histories.values()):
        raise ValueError("Missing history")
    return Lineages(stock, start, histories)


def library(db):
    """Only the four geometry tables are required."""
    (cut,) = joined.rows(db, "cuts", "geometry")
    if cut["sha256"] != recipe.PIN:
        raise ValueError("Unknown stock")
    stock = recipe.from_tables(db, recipe.parse(cut["content"].encode()))
    return factory(
        stock, joined.rows(db, "paths", "geometry"), joined.rows(db, "edits", "geometry")
    )


def pool(panel):
    names = {u["carbon_sha256"]: u["name"] for u in panel["cases"]}
    for root, arm in BRANCHES:
        for i, key in enumerate(panel["groups"][root][arm]):
            yield dict(root=root, arm=arm, position=i, carbon_sha256=key, gear=names[key])


def inputs(panel):
    for row, i in zip(panel["cases"], panel["index"], strict=True):
        yield dict(gear=row["name"], carbon_sha256=row["carbon_sha256"], context=i, **row["inputs"])


def questions(role, panel):
    """One question per finalist and view. The ungraded historical controls are excluded."""
    if role not in old.ROLES:
        raise ValueError("Use forecaster or inspector")
    for j, row in enumerate(panel["cases"]):
        for shift in p.SHIFTS:
            prompt = old.question(role, row["inputs"], j, shift)["prompt"]
            yield dict(id=f"{row['name']}-{role}-{shift}", prompt=prompt)


def readouts(tape):
    values = t.unpack(tape)
    for k in c.order(False):
        for i, r in enumerate(values[k]):
            yield dict(
                player=k,
                id=i // len(p.SHIFTS),
                shift=p.SHIFTS[i % len(p.SHIFTS)],
                logits=r.tolist(),
            )


def recover(db):
    values = {}
    rows = joined.rows(db, "readouts", "finalists")
    for k in c.order(False):
        buf = np.empty((q.N, 2 * p.COLS), dtype="<f4")
        for j in range(q.N):
            r = next(rows, None)
            if (
                not r
                or r["player"] != k
                or r["id"] != j // len(p.SHIFTS)
                or r["shift"] != p.SHIFTS[j % len(p.SHIFTS)]
                or len(r["logits"]) != 2 * p.COLS
            ):
                raise ValueError("Unexpected context, shift, score or order")
            buf[j] = r["logits"]
        values[k] = buf
    if next(rows, None) is not None:
        raise ValueError("Extra scores")
    return t.pack(values)


def forecasts(choices):
    book = choices["forecasts"]
    for role, part in zip(old.ROLES, ("probabilities", "inspection"), strict=True):
        rows = []
        for player, batch in sorted(book[part].items()):
            for j, (gear, values) in enumerate(zip(book["names"], batch, strict=True)):
                rows.append(dict(player=player, id=j, gear=gear, values=values))
        yield role, rows


def tickets(choices):
    for root in STARTS:
        for player in e.METHODS:
            gear = choices["tickets"][root][player]
            yield dict(
                root=root,
                player=player,
                gear=gear,
                carbon_sha256=choices["jobs"][gear]["carbon_sha256"],
            )


def replay(db):
    """Replay the recorded searches and grade their signed trials without a GPU or simulator."""
    from . import lineage_replay

    return lineage_replay.run(db)
