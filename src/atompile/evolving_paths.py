"""One-for-one moving carbon exchanges on four known starts with new exposed sites."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from . import cut_load_test as loads
from . import two_bridges as bridge
from .fetch import digest

r = bridge.rf
cut = r.cut
encode, stamp, read = r.encode, r.stamp, r.read
CONFIG = Path("configs/evolving-paths.json")
PIN = "fce9e40cb4af876092e769c20dc2f41151ab815f3736d5ff15a426f035d256bc"
ROOTS = Path("reports/evolving-roots.json")
SEARCH = Path("reports/evolving-search.json")
RAW = Path("reports/evolving-search.json.gz")
QUESTIONS = Path("reports/evolving-questions.json")
CHOICES = Path("reports/evolving-choices.json")
RESULT = Path("reports/evolving-paths.json")
STARTS = ("four-04-07-14-15", "four-04-10-13-15", "four-04-10-15-16", "four-09-10-15-19")
ARMS = ("field", "shuffle")
METHODS = (*ARMS, "margin", "base", "supervised", "fixed", "league")
RADIUS = 10
ROUNDS = 12
BUDGET = 32
WIDTH = 4
KEEP = 7
SEED = 730814
MASS = 121_998_151
GEOMETRY = (*r.REJECTED, "irreversible")
SIZE = 2_000_000
LIMIT = 22_000_000
TAGS = tuple(cut.service.key(pair, s) for pair, s in cut.service.AXES)


def plan():
    cfg = read(CONFIG, PIN, 16_000)
    search = cfg["search"]
    if (
        tuple(cfg["starts"]) != STARTS
        or cfg["root"] != cut.START
        or search["radius"] != RADIUS
        or list(ARMS) != search["methods"]
        or tuple(cfg["nomination"]["policies"]) != METHODS
        or tuple(search[k] for k in ("rounds", "width", "finalists", "trials", "seed"))
        != (ROUNDS, WIDTH, KEEP, BUDGET, SEED)
        or cfg["constraints"]["mass_mDa"] != MASS
        or MASS != r.MASS
        or cfg["test"]["torque_pN_nm"] != cut.TORQUE
        or cut.TORQUE != 1070
    ):
        raise ValueError("Different edit challenge")
    for name, pin in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or digest(path) != pin:
            raise ValueError("Different input " + name)
    return cfg


@dataclass(frozen=True)
class Stock:
    original: frozenset[int]
    covered: frozenset[int]
    counts: tuple[int, ...]
    features: dict
    roots: dict

    def witness(self, removed):
        return sorted(self.original.symmetric_difference(removed) - self.covered)


def stock():
    cfg = plan()

    def load(name):
        f = Path("reports") / (name + ".json")
        return read(f, cfg["sources"][str(f)], 12_000_000)

    initial = load("trim-exchange")["drawings"][cut.START]
    earlier = load("four-cuts-list")
    measured = load("four-cuts")["drawings"]
    f = load("restored-paths-list")["features"]
    if (
        stamp(f) != bridge.SOURCE
        or f["chains"][:20] != earlier["features"]["chains"]
        or initial["carbon_sha256"] != f["carbon_sha256"]
        or cut.edge.stamp(initial["removed"]) != f["carbon_sha256"]
        or len(f["chains"]) != 97
        or sorted(k for k, v in measured.items() if v["group"] == "four") != list(STARTS)
    ):
        raise ValueError("Different parent and edit menu")
    covered = frozenset(j for row in f["chains"] for j in row[1])
    original = frozenset(initial["removed"])
    counts = tuple(a - b for a, b in zip(f["composition"], r.LOSS, strict=True))
    roots = {}
    solved = {
        x["carbon_sha256"]: x for x in earlier["drawings"]["four"] if x["status"] == "eligible"
    }
    for name in STARTS:
        d = measured[name]
        row = solved[d["carbon_sha256"]]
        ids = cut.sites(initial, f["chains"], d["paths"])
        if (
            d["mass_mDa"] != MASS
            or row["paths"] != d["paths"]
            or d["removed"] != ids
            or cut.edge.stamp(ids) != row["carbon_sha256"]
            or row["margin"] != margin(f, row["k_A2"])
            or original.symmetric_difference(ids) - covered
        ):
            raise ValueError("Unexpected starting wheel")
        roots[name] = dict(removed=ids, **row)
    return Stock(original, covered, counts, f, roots)


def margin(features, k):
    return cut.minimum_margin(features["angles_mdeg"], features["k_A2"], k)


def estimates(f, k):
    if k is None:
        raise ValueError("No simultaneous solution")
    detail = loads.estimates(f, dict(k_A2=k))
    return {key: detail[key]["deflection_mdeg"] * cut.TORQUE / 1000 for key in TAGS}


def promptable(features, k):
    return k is not None and all(
        1 <= v < 100 and 1000 <= round(v * 1000) < 100000 for v in estimates(features, k).values()
    )


def shuffled(root, depth, parent, remove, fill):
    return stamp([SEED, root, depth, parent, list(remove), list(fill)])


def ranking(record):
    if type(record["margin"]) is not int:
        raise ValueError("Missing margin")
    return -record["margin"], record["carbon_sha256"]


def best(rows, n=WIDTH):
    return sorted((row for row in rows if row["margin"] is not None), key=ranking)[:n]


def step(stock, prior, cut_sites, fill_sites):
    if (
        not 2 <= len(cut_sites) == len(fill_sites) <= 10
        or any(type(x) is not int or x < 0 for x in (*cut_sites, *fill_sites))
        or any(list(v) != sorted(set(v)) for v in (cut_sites, fill_sites))
        or not set(fill_sites) <= prior
        or set(cut_sites) & prior
    ):
        raise ValueError("Invalid chain exchange")
    changed = prior.difference(fill_sites).union(cut_sites)
    if len(changed) != len(stock.original) + 24 or not stock.witness(changed):
        raise ValueError("No new carbon position outside the initial edit paths")
    return changed


def validate(row, stock, arm):
    k = row["k_A2"]
    prior = row["estimate"]
    if (
        type(row["caps"]) is not int
        or row["caps"] <= 0
        or type(row["center_change_A"]) is not float
        or not 0 <= row["center_change_A"] <= 0.05
        or (arm == "field") != (prior is not None)
        or row["margin"] != margin(stock.features, k)
        or (
            k is not None
            and (
                len(k) != 4
                or any(type(x) is not float or not math.isfinite(x) or x <= 0 for x in k)
            )
        )
    ):
        raise ValueError("Invalid solved response or geometry")
    if prior is not None:
        x = prior["lower"]
        if (
            type(prior["margin"]) is not int
            or len(x) != 4
            or any(type(y) is not float or not math.isfinite(y) for y in x)
            or (k is not None and any(y > 1 / z + 1e-10 for y, z in zip(x, k, strict=True)))
        ):
            raise ValueError("Impossible lower bound on work")
        angles = stock.features["angles_mdeg"]
        shape = stock.features["k_A2"]
        terms = [
            cut.service.margin(angles[cut.service.key(pair, s)] * z * max(y, 0))
            for pair, z, y in zip(cut.service.PAIRS, shape, x, strict=True)
            for s in cut.service.SIGNS
        ]
        if prior["margin"] != round(cut.SCALE * min(terms)):
            raise ValueError("Changed response estimate")


def registered(pin):
    book = read(ROOTS, pin, SIZE)
    if (
        book["version"] != "evolving-roots-1"
        or book["protocol"] != PIN
        or set(book["roots"]) != set(STARTS)
    ):
        raise ValueError("Mismatched initial population")
    for root, x in book["roots"].items():
        if set(x["arms"]) != set(ARMS) or any(
            len(j["proposals"]) != BUDGET for j in x["arms"].values()
        ):
            raise ValueError(f"Different first round at {root}")
    return book


def assess_menu(menus, parents, children):
    keys = [d["carbon_sha256"] for d in parents]
    if (
        [v["parent"] for v in menus] != keys
        or len(keys) != len(set(keys))
        or len(children) > BUDGET
        or len(children) != sum(x["tried"] for x in menus)
    ):
        raise ValueError("Changed parent order or generation size")
    active = {k: [] for k in keys}
    for child in children:
        if child["parent"] not in active:
            raise ValueError("Cannot reach child")
        active[child["parent"]].append(child["rank"])
    expected = []
    for j in range(BUDGET):
        expected.extend(k for k in keys if len(active[k]) > j)
    if [c["parent"] for c in children] != expected:
        raise ValueError("Different turn order")
    for desc in menus:
        ranks = active[desc["parent"]]
        n = desc["examined"]
        short = len(children) < BUDGET
        skipped = desc["skipped"]
        if (
            any(
                type(v) is not int
                for v in (desc["available"], desc["novel"], desc["tried"], n, *ranks)
            )
            or not 0 <= len(ranks) == desc["tried"] <= n <= desc["novel"] <= desc["available"]
            or short
            and n != desc["novel"]
            or sorted(set(ranks)) != ranks
            or any(i < 0 or i >= n for i in ranks)
            or set(skipped) - set((*GEOMETRY, "repeated"))
            or any(type(v) is not int or v < 1 for v in skipped.values())
            or len(ranks) + sum(skipped.values()) != n
            or len(desc["ranking"]) != 64
        ):
            raise ValueError("Invalid action history")


def history(stock, roots, root, arm, rounds):
    """Rebuild every occupied carbon set by walking parent references in order."""
    start = stock.roots[root]
    parents = [start]
    initial = roots["roots"][root]
    original = frozenset(start["removed"])
    if initial["base"] != start["carbon_sha256"] or initial["margin"] != start["margin"]:
        raise ValueError("Different root identity")
    inventory = {start["carbon_sha256"]: original}
    all_rows = []
    summaries = []
    if not 1 <= len(rounds) <= ROUNDS:
        raise ValueError("Missing trajectory")
    for depth, block in enumerate(rounds, 1):
        items = block["children"]
        key = block["menus"]
        if block["round"] != depth or not parents:
            raise ValueError("Missing or repeated round")
        if depth == 1:
            trial = dict(
                menus=key,
                proposals=[
                    {k: v for k, v in d.items() if k not in ("k_A2", "margin")} for d in items
                ],
            )
            if encode(trial) != encode(initial["arms"][arm]):
                raise ValueError("Changed initial proposals")
        assess_menu(key, parents, items)
        for row in items:
            validate(row, stock, arm)
            new = step(stock, inventory[row["parent"]], row["remove"], row["fill"])
            name = row["carbon_sha256"]
            if (
                name in inventory
                or name != cut.edge.stamp(sorted(new))
                or row["novel"] != stock.witness(new)
            ):
                raise ValueError("Duplicated body, incorrect identity or original site")
            inventory[name] = new
            all_rows.append(dict(row, depth=depth, changed=len(new.symmetric_difference(original))))
        parents = best(items)
        leaders = best(all_rows, 1)
        summaries.append(
            dict(
                generation=depth,
                parents=len(key),
                moves=sum(v["available"] for v in key),
                outside=sum(v["novel"] for v in key),
                examined=sum(v["examined"] for v in key),
                attempts=len(items),
                solved=sum(v["margin"] is not None for v in items),
                in_band=sum(v["margin"] is not None and v["margin"] >= 0 for v in items),
                best=parents[0]["margin"] if parents else None,
                best_so_far=leaders[0]["margin"] if leaders else None,
            )
        )
    if parents and len(rounds) != ROUNDS:
        raise ValueError("Stopped early with a viable parent")
    offered = [v for v in all_rows if promptable(stock.features, v["k_A2"])]
    short = best(offered, KEEP)
    if len(short) != KEEP:
        raise ValueError("Not enough resolved and representable finalists")
    leader = short[0]
    finalist_keys = (
        "carbon_sha256",
        "k_A2",
        "margin",
        "caps",
        "center_change_A",
        "depth",
        "changed",
        "novel",
    )
    finalists = [{k: x[k] for k in finalist_keys} for x in short]
    summary = dict(
        start=start["margin"],
        attempts=len(all_rows),
        solved=sum(v["margin"] is not None for v in all_rows),
        in_band=sum(v["margin"] is not None and v["margin"] >= 0 for v in all_rows),
        representable=len(offered),
        deeper=len({j for v in all_rows for j in v["novel"]}),
        best=best(all_rows, 1)[0]["margin"],
        gain=leader["margin"] - start["margin"],
        proposals=finalists,
        rounds=summaries,
    )
    return summary, inventory


def review(pin, book, data):
    old = stock()
    if set(data) != set(STARTS) or any(set(group) != set(ARMS) for group in data.values()):
        raise ValueError("Different initial populations")
    stats = {}
    lookup = {}
    for root in STARTS:
        stats[root] = {}
        for arm in ARMS:
            summary, inventory = history(old, book, root, arm, data[root][arm])
            stats[root][arm] = summary
            for key, sites in inventory.items():
                if key in lookup and lookup[key] != sites:
                    raise ValueError("Conflicting carbon identities")
                lookup[key] = sites
    finalists = {
        x["carbon_sha256"]
        for group in stats.values()
        for d in group.values()
        for x in d["proposals"]
    }
    choices = {k: sorted(lookup[k]) for k in sorted(finalists)}
    totals = {
        arm: {
            key: sum(stats[root][arm][key] for root in STARTS)
            for key in ("attempts", "solved", "in_band", "representable")
        }
        for arm in ARMS
    }
    diff = {k: stats[k]["field"]["best"] - stats[k]["shuffle"]["best"] for k in STARTS}
    result = dict(
        version="evolving-search-1",
        protocol=PIN,
        roots=pin,
        code=book["reader"],
        populations=stats,
        totals=totals,
        advantage=diff,
        unique=len(lookup) - len(STARTS),
        finalists=len(choices),
        trials=sum(v["attempts"] for v in totals.values()),
        traversals=2,
    )
    return result, choices


def locked(pin):
    doc = read(SEARCH, pin, SIZE)
    book = registered(doc["roots"])
    raw = read(RAW, doc["archive"], LIMIT, True)
    result, choices = review(doc["roots"], book, raw)
    if encode(dict(result, archive=doc["archive"])) != SEARCH.read_bytes():
        raise ValueError("Different trajectory or spring report")
    return doc, choices
