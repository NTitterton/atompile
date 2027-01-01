"""Read and independently grade a search that trades two cuts for one bridge."""

from __future__ import annotations

import math
from pathlib import Path

from . import evolving_paths as e
from .fetch import digest

encode, stamp, read = e.encode, e.stamp, e.read
CONFIG = Path("configs/split-paths.json")
PIN = "ffe74ec0954bbde4fcd1ad1d5fc702d44f4aa6995e5d22e4df6a620791faeb2a"
MENU = Path("reports/split-menus.json")
SEARCH = Path("reports/split-search.json")
RAW = SEARCH.with_suffix(".json.gz")
RESULT = Path("reports/split-paths.json")
STARTS = ("grown-019", "grown-032", "grown-033", "grown-040")
ANCHORS = ("parent", "reference")
NOMINEES = (*ANCHORS, "initial")
OFFSETS = (0, 1, 2)
DEPTH, WIDTH, COUNT = 10, 2, 24
SIZE, LIMIT = 4_000_000, 18_000_000
FIELDS = ("carbon_sha256", "caps", "center_change_A", "remove", "fill", "parent")
MINUS = (
    "repeated",
    "irreversible",
    "no witness",
    "terminal carbon",
    "converging caps",
    "protected site",
    "imbalance",
    "cap clearance",
    "changed valence",
    "disconnected",
)


def formula(loss):
    """Follower C, H, C-C bonds and pair mass in millidaltons."""
    if type(loss) is not int or loss not in OFFSETS:
        raise ValueError("Invalid number of carbons removed")
    return (6589 - loss, 3504, 11426 - 2 * loss, e.MASS - 2016 - 12011 * loss)


def calibration(doc, stock, name):
    if name not in STARTS:
        raise ValueError("Unexpected split start")
    tests = doc["results"][name]["directions"]
    job = doc["jobs"][name]
    draw = doc["drawings"][name]
    scores = {tag: tests[tag]["along_mdeg"] for tag in e.TAGS}
    if (
        draw["carbon_sha256"] != e.cut.edge.stamp(draw["removed"])
        or job["carbon_sha256"] != draw["carbon_sha256"]
        or draw["mass_mDa"] != e.MASS
        or job["novel"] != stock.witness(draw["removed"])
        or sorted(tests) != sorted(e.TAGS)
        or not all(row["valid"] and row["returns"] for row in tests.values())
        or any(
            tests[tag]["passed"] != (20 <= v <= 40)
            or not math.isfinite(v)
            or (v > 40) != tag.startswith("26")
            or v < 20
            for tag, v in scores.items()
        )
        or job["margin"] != e.margin(stock.features, job["k_A2"])
    ):
        raise ValueError("Changed starting wheel or load grades")
    return dict(
        parent=dict(k_A2=job["k_A2"], angles_mdeg=scores),
        reference={k: stock.features[k] for k in ("k_A2", "angles_mdeg")},
    )


def inputs():
    cfg = read(CONFIG, PIN, 18000)
    for name, sha in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or digest(path) != sha:
            raise ValueError("Different split source " + name)
    search = cfg["search"]
    if (
        tuple(cfg["starts"]) != STARTS
        or tuple(cfg["offsets"]) != OFFSETS
        or [formula(t)[3] for t in OFFSETS] != cfg["mass_mDa"]
        or cfg["service"]["torque_pN_nm"] != e.cut.TORQUE
        or tuple(search["anchors"]) != ANCHORS
        or tuple(search["nominees"]) != NOMINEES
        or tuple(search[k] for k in ("depth", "per_anchor", "per_generation", "radius", "scale"))
        != (DEPTH, WIDTH, COUNT, e.RADIUS, e.cut.SCALE)
    ):
        raise ValueError("Different search settings")
    old = read(e.RESULT, cfg["sha256"], SIZE)
    stock = e.stock()
    if (
        stock.counts != (6589, 3506, 11425)
        or old["protocol"] != e.PIN
        or old["choices"] != cfg["sources"][str(e.CHOICES)]
        or old["search"] != cfg["sources"][str(e.SEARCH)]
        or sorted(
            k for k, x in old["results"].items() if x["successes"] == 6 and x["returned"] == 8
        )
        != list(STARTS)
    ):
        raise ValueError("Different six-pass panel")
    return stock, {
        name: dict(root=old["drawings"][name], calibration=calibration(old, stock, name))
        for name in STARTS
    }


def key(name, loss):
    formula(loss)
    if name not in STARTS:
        raise ValueError("Unexpected parent")
    return f"{name}-{loss}"


def groups():
    return [(name, n) for name in STARTS for n in OFFSETS]


def project(x, work):
    """Match the field estimator's products in the same order."""
    if len(work) != 4 or len(x["k_A2"]) != 4 or any(not math.isfinite(y) for y in work):
        raise ValueError("Invalid lower work bound")
    values = []
    for pair, k, b in zip(e.cut.service.PAIRS, x["k_A2"], work, strict=True):
        for sign in e.cut.service.SIGNS:
            a = x["angles_mdeg"][e.cut.service.key(pair, sign)]
            values.append(e.cut.service.margin(a * k * max(0, b)))
    return round(e.cut.SCALE * min(values))


def margins(calibration, k):
    return {name: e.margin(calibration[name], k) for name in ANCHORS}


def best(rows, anchor, n):
    if anchor not in ANCHORS or type(n) is not int or n < 1:
        raise ValueError("Invalid nomination")
    ok = [x for x in rows if x["k_A2"] is not None]
    return sorted(ok, key=lambda x: (-x["margin"][anchor], x["carbon_sha256"]))[:n]


def parents(rows, depth):
    order = ANCHORS if depth % 2 else ANCHORS[::-1]
    by = {mode: best(rows, mode, WIDTH) for mode in order}
    return [(mode, by[mode][i]) for i in range(WIDTH) for mode in order if i < len(by[mode])]


def change(stock, ids, row, loss, first):
    formula(loss)
    cut, gap = row["remove"], row["fill"]
    if (
        not isinstance(cut, list)
        or len(cut) != (2 if first else 1)
        or any(
            not isinstance(v, list)
            or not 2 <= len(v) <= 10
            or any(type(i) is not int or i < 0 for i in v)
            or v != sorted(set(v))
            for v in [*cut, gap]
        )
        or cut != sorted(cut)
    ):
        raise ValueError("Invalid path list")
    remove = {i for p in cut for i in p}
    if (
        len(remove) != sum(map(len, cut))
        or remove.intersection(ids)
        or not set(gap) <= ids
        or len(remove) - len(gap) != (loss if first else 0)
    ):
        raise ValueError("Invalid split exchange")
    child = ids.difference(gap).union(remove)
    if (
        len(child) != len(stock.original) + 24 + loss
        or not stock.witness(child)
        or row["parent"] != e.cut.edge.stamp(sorted(ids))
        or row["carbon_sha256"] != e.cut.edge.stamp(sorted(child))
    ):
        raise ValueError("Different edit identity or parent")
    return child


def valid_hash(value):
    return type(value) is str and len(value) == 64 and all(i in "0123456789abcdef" for i in value)


def identity(row):
    return {k: row[k] for k in FIELDS}


def geometry(row):
    if (
        not valid_hash(row["carbon_sha256"])
        or type(row["caps"]) is not int
        or row["caps"] < 1
        or type(row["center_change_A"]) is not float
        or not 0 <= row["center_change_A"] <= 0.05
    ):
        raise ValueError("Bad split geometry")


def prepared(pin):
    stock, roots = inputs()
    book = read(MENU, pin, SIZE)
    if (
        book["protocol"] != PIN
        or book["version"] != "split-menus-1"
        or any(not valid_hash(x) for x in book["source"].values())
        or not book["source"]
        or set(book["panels"]) != {key(*x) for x in groups()}
    ):
        raise ValueError("Unexpected source panel")
    for start, n in groups():
        panel = book["panels"][key(start, n)]
        base = roots[start]["root"]
        ids = frozenset(base["removed"])
        entries = panel["accepted"]
        rejected = panel["rejections"]
        if (
            not valid_hash(panel["menu"])
            or not entries
            or panel["count"] != len(entries) + sum(rejected.values())
            or any(k not in MINUS or type(v) is not int or v < 1 for k, v in rejected.items())
            or panel["formula"] != list(formula(n))
            or panel["start"] != base["carbon_sha256"]
            or len({x["carbon_sha256"] for x in entries}) != len(entries)
            or entries != sorted(entries, key=lambda x: (x["remove"], x["fill"]))
        ):
            raise ValueError("Different menu, composition or skips")
        for row in entries:
            if row != identity(row):
                raise ValueError("Unregistered properties on initial design")
            geometry(row)
            change(stock, ids, row, n, True)
    return book, stock, roots


def inspect_streams(menus, streams, rows):
    if (
        [(t["anchor"], t["parent"]) for t in menus] != [(q, r["carbon_sha256"]) for q, r in streams]
        or len(rows) > COUNT
        or sum(t["sent"] for t in menus) != len(rows)
    ):
        raise ValueError("Different frontier or trial total")
    queue = []
    for j, m in enumerate(menus):
        issued = [row["rank"] for row in rows if row["stream"] == j]
        examined = m["examined"]
        if (
            not all(type(m[k]) is int and m[k] >= 0 for k in ("sent", "examined", "available"))
            or not all(
                type(v) is int and v > 0 and reason in MINUS for reason, v in m["skipped"].items()
            )
            or not valid_hash(m["order"])
            or not examined <= m["available"]
            or (len(rows) < COUNT and examined != m["available"])
            or m["sent"] != len(issued)
            or len(issued) + sum(m["skipped"].values()) != examined
            or any(type(i) is not int or i < 0 or i >= examined for i in issued)
            or issued != sorted(set(issued))
        ):
            raise ValueError("Inconsistent search stream")
    for turn in range(COUNT):
        queue.extend(j for j, m in enumerate(menus) if m["sent"] > turn)
    if [r["stream"] for r in rows] != queue:
        raise ValueError("Skipped turn or reordered frontier")


def check_stage(stock, root, offset, panel, lookup, prior, block, depth):
    rows = block["rows"]
    calibration = root["calibration"]
    streams = parents(prior, depth) if depth else []
    if block["round"] != depth:
        raise ValueError("Skipped round")
    if depth == 0:
        if block["menus"] or [identity(r) for r in rows] != panel["accepted"]:
            raise ValueError("Incorrect initial pool")
    else:
        if not streams:
            raise ValueError("Empty frontier")
        inspect_streams(block["menus"], streams, rows)
    allowed = set(FIELDS) | {"k_A2", "margin"}
    for row in rows:
        geometry(row)
        h, p = row["carbon_sha256"], row["parent"]
        if h in lookup or p not in lookup:
            raise ValueError("Unreachable or duplicated candidate")
        changed = change(stock, lookup[p], row, offset, not depth)
        k = row["k_A2"]
        if row["margin"] != margins(calibration, k):
            raise ValueError("Different calibrated margins")
        if depth == 0:
            if set(row) != allowed:
                raise ValueError("Unexpected root score")
        else:
            anchor, source = streams[row["stream"]]
            work = row["lower"]
            if (
                set(row) != allowed | {"lower", "estimate", "stream", "rank"}
                or p != source["carbon_sha256"]
                or row["estimate"] != project(calibration[anchor], work)
                or k is not None
                and any(b > 1 / t + 1e-10 for b, t in zip(work, k, strict=True))
            ):
                raise ValueError("Invalid field estimate or predecessor")
        lookup[h] = changed


def evaluate_panel(stock, root, n, panel, stages):
    parent = root["root"]
    found = {parent["carbon_sha256"]: frozenset(parent["removed"])}
    pool = []
    prior = []
    if not 1 <= len(stages) <= DEPTH + 1:
        raise ValueError("Bad stage count")
    for depth, block in enumerate(stages):
        check_stage(stock, root, n, panel, found, prior, block, depth)
        prior = block["rows"]
        pool.extend(prior)
    if len(stages) <= DEPTH and best(prior, "parent", 1):
        raise ValueError("Search cut short")
    original = stages[0]["rows"]
    winners = {k: best(pool, k, 1)[0] for k in ANCHORS if best(pool, k, 1)}
    if best(original, "parent", 1):
        winners["initial"] = best(original, "parent", 1)[0]
    if set(winners) != set(NOMINEES):
        raise ValueError("No solved first-generation design")
    visits = {
        r["carbon_sha256"]: (i, j)
        for i, group in enumerate(stages)
        for j, r in enumerate(group["rows"])
    }
    estimates = {
        k: {anchor: e.estimates(f, r["k_A2"]) for anchor, f in root["calibration"].items()}
        for k, r in winners.items()
    }
    summary = dict(
        start=parent["carbon_sha256"],
        mass_mDa=formula(n)[-1],
        rounds=len(stages) - 1,
        trials=len(pool),
        solved=sum(r["k_A2"] is not None for r in pool),
        inside={
            k: sum(x["margin"][k] is not None and x["margin"][k] >= 0 for x in pool)
            for k in ANCHORS
        },
        predictions=estimates,
        choices={
            k: dict(
                carbon_sha256=r["carbon_sha256"],
                margin=r["margin"],
                address=list(visits[r["carbon_sha256"]]),
            )
            for k, r in winners.items()
        },
    )
    return summary, winners, found


def review(pin, book, stock, roots, data):
    if set(data) != set(book["panels"]):
        raise ValueError("Incomplete split search")
    panels, jobs, tickets, seen = {}, {}, {}, {}
    for start, n in groups():
        group = key(start, n)
        summary, winners, found = evaluate_panel(
            stock, roots[start], n, book["panels"][group], data[group]
        )
        panels[group] = summary
        tickets[group] = {}
        for stage in data[group]:
            for row in stage["rows"]:
                carbon = row["carbon_sha256"]
                unique = stamp([n, row["k_A2"], row["caps"], row["center_change_A"]])
                if seen.setdefault(carbon, unique) != unique:
                    raise ValueError("Inconsistent results for the same drawing")
        for anchor, r in winners.items():
            token = r["carbon_sha256"]
            name = "split-" + token[:12]
            job = dict(
                carbon_sha256=token,
                loss=n,
                removed=sorted(found[token]),
                caps=r["caps"],
                center_change_A=r["center_change_A"],
                k_A2=r["k_A2"],
            )
            if jobs.setdefault(name, job) != job:
                raise ValueError("Conflicting nominees")
            tickets[group][anchor] = name
    return dict(
        version="split-search-1",
        protocol=PIN,
        menus=pin,
        source=book["source"],
        traversals=2,
        trials=sum(g["trials"] for g in panels.values()),
        unique=len(seen),
        solved=sum(g["solved"] for g in panels.values()),
        panels=panels,
        jobs=jobs,
        tickets=tickets,
    )


def locked(pin):
    report = read(SEARCH, pin, SIZE)
    book, stock, roots = prepared(report["menus"])
    data = read(RAW, report["archive"], LIMIT, True)
    summary = review(report["menus"], book, stock, roots, data)
    if encode(dict(summary, archive=report["archive"])) != SEARCH.read_bytes():
        raise ValueError("Different recovered split winners")
    return report
