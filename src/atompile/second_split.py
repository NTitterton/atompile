"""Verify the second split of a qualified wheel, continued at three lower masses."""

from __future__ import annotations

from pathlib import Path

from . import split_drive as drive
from . import split_loads as previous
from .fetch import digest

s = previous.s
e, encode, stamp, read = s.e, s.encode, s.stamp, s.read
CONFIG = Path("configs/second-split.json")
PIN = "aba574499caad9d7150cb34d6f5b93925464829c34684e15b8d795dce605f8f7"
MENU = Path("reports/second-split-menus.json")
SEARCH = Path("reports/second-split-search.json")
RAW = SEARCH.with_suffix(".json.gz")
QUESTIONS = Path("reports/second-ballot-prompts.json")
CHOICES = Path("reports/second-ballot.json")
RESULT = Path("reports/second-split.json")
START = "split-e5fe5d9e31f1"
LOSSES = (7, 10, 14)
DEPTH, WIDTH, COUNT, KEEP = 16, 4, 24, 16
SIZE, LIMIT = 4_000_000, 18_000_000
FIELDS, MINUS = s.FIELDS, s.MINUS
valid_hash, geometry, identity = s.valid_hash, s.geometry, s.identity
ranking = e.ranking


def formula(n):
    """Follower C, H and C-C counts, then pair mass in mDa."""
    if type(n) is not int or n not in LOSSES:
        raise ValueError("Unknown carbon budget")
    return 6588 - n, 3502, 11425 - 2 * n, 121_984_124 - 2016 - 12011 * n


def key(name, loss):
    formula(loss)
    if name != START:
        raise ValueError("Wrong qualified parent")
    return f"minus-{loss}"


def groups():
    return [(START, n) for n in LOSSES]


def settings():
    cfg = read(CONFIG, PIN, 24000)
    search = cfg["search"]
    if (
        cfg["version"] != "second-split-1"
        or cfg["start"]["name"] != START
        or cfg["limit_mDa"] != 121900000
        or tuple(b["loss"] for b in cfg["menus"]) != LOSSES
        or tuple(search[a] for a in ("depth", "width", "per_generation", "keep", "radius", "scale"))
        != (DEPTH, WIDTH, COUNT, KEEP, e.RADIUS, e.cut.SCALE)
        or COUNT != s.COUNT
        or cfg["service"]["torque_pN_nm"] != e.cut.TORQUE
        or any(
            Path(f).is_symlink() or not Path(f).is_file() or digest(Path(f)) != k
            for f, k in cfg["sources"].items()
        )
    ):
        raise ValueError("Different measurement, method or signed fixture")
    for m in cfg["menus"]:
        if (
            tuple(m[k] for k in ("carbon", "hydrogen", "bonds", "mass_mDa")) != formula(m["loss"])
            or not m["mass_mDa"] < cfg["limit_mDa"]
        ):
            raise ValueError("Wrong carbon counts, bonds or mass")
    return cfg


def inputs():
    cfg = settings()
    source = cfg["sources"]
    doc = read(s.RESULT, source[str(s.RESULT)], SIZE)
    search = read(s.SEARCH, source[str(s.SEARCH)], SIZE)
    run = read(drive.OUT, source[str(drive.OUT)], SIZE)
    names = doc["decision"]
    root = doc["drawings"][START]
    row = doc["results"][START]
    job = doc["jobs"][START]
    if (
        doc["protocol"] != s.PIN
        or run["protocol"] != drive.PIN
        or doc["nominal_pN_nm"] != 1070
        or doc["raw"] != source[str(s.RESULT.with_suffix(".json.gz"))]
        or search["archive"] != source[str(s.RAW)]
        or run["archive"] != source[str(drive.RAW)]
        or doc["search"] != run["search"]
        or doc["search"] != source[str(s.SEARCH)]
        or job != search["jobs"][START]
        or previous.grade(search, doc["drawings"], doc["results"]) != names
        or names["selected"] != START
        or names["diagnostic"]
        or run["panel"]["selected"] != START
        or run["panel"]["diagnostic"]
        or run["success"] is not True
        or run["results"][START]["joint_pass"] is not True
        or any(root[k] != v for k, v in cfg["start"].items())
        or root["mass_mDa"] != 121_984_124
        or root["follower_atoms"] != 6588 + 3504
        or root["removed"] != sorted(set(root["removed"]))
        or row["nominal_pN_nm"] != 1070
        or row["successes"] != 8
        or row["returned"] != 8
        or row["valid"] != 8
    ):
        raise ValueError("Not the registered static and motion winner")
    angles = {t: row["directions"][t]["along_mdeg"] for t in e.TAGS}
    calibration = dict(k_A2=job["k_A2"], angles_mdeg=angles)
    if not all(20 <= a <= 40 for a in angles.values()) or e.margin(
        calibration, job["k_A2"]
    ) != round(e.cut.SCALE * row["margin_mdeg"]):
        raise ValueError("Different reference angles")
    stock = e.stock()
    if len(root["removed"]) != len(stock.original) + 25 or not stock.witness(root["removed"]):
        raise ValueError("Missing original edits")
    return stock, {START: dict(root=root, calibration=calibration)}


def change(stock, ids, row, loss, first):
    formula(loss)
    cut, gap = row["remove"], row["fill"]
    if (
        type(first) is not bool
        or not isinstance(cut, list)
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
        raise ValueError("Invalid exchange paths")
    remove = {i for part in cut for i in part}
    if (
        len(remove) != sum(map(len, cut))
        or remove.intersection(ids)
        or not set(gap) <= ids
        or len(remove) - len(gap) != (loss if first else 0)
    ):
        raise ValueError("Wrong size or direction of exchange")
    child = ids.difference(gap).union(remove)
    if (
        len(child) != len(stock.original) + 25 + loss
        or not stock.witness(child)
        or row["parent"] != e.cut.edge.stamp(sorted(ids))
        or row["carbon_sha256"] != e.cut.edge.stamp(sorted(child))
    ):
        raise ValueError("Different composition, identity or ancestor")
    return child


def predictions(calibration, k):
    """Both the observed angles and the estimate correspond to 1070 pN nm."""
    if k is None:
        raise ValueError("No spring solution")
    e.margin(calibration, k)
    ratio = {
        pair: a / b for pair, a, b in zip(e.cut.service.PAIRS, calibration["k_A2"], k, strict=True)
    }
    return {
        e.cut.service.key(pair, sign): calibration["angles_mdeg"][e.cut.service.key(pair, sign)]
        * ratio[pair]
        for pair, sign in e.cut.service.AXES
    }


def promptable(calibration, k):
    return k is not None and all(
        1 <= v < 100 and 1000 <= round(v * 1000) < 100000
        for v in predictions(calibration, k).values()
    )


def best(rows, n=1):
    return e.best(rows, n)


def parents(rows):
    by_rank = best(rows, len(rows))
    founders = set()
    chosen = []
    rest = []
    for r in by_rank:
        k = r["ancestor"]
        if k in founders:
            rest.append(r)
        else:
            founders.add(k)
            chosen.append(r)
        if len(chosen) == WIDTH:
            break
    return (chosen + rest)[:WIDTH]


def prepared(pin):
    stock, roots = inputs()
    book = read(MENU, pin, SIZE)
    if (
        book["protocol"] != PIN
        or book["version"] != "second-split-menus-1"
        or any(not valid_hash(x) for x in book["source"].values())
        or not book["source"]
        or set(book["panels"]) != {key(*x) for x in groups()}
    ):
        raise ValueError("Unexpected source panel")
    limits = {k["loss"]: k for k in settings()["menus"]}
    for start, n in groups():
        panel = book["panels"][key(start, n)]
        base = roots[start]["root"]
        ids = frozenset(base["removed"])
        entries = panel["accepted"]
        rejected = panel["rejections"]
        if (
            not valid_hash(panel["menu"])
            or not entries
            or len(entries) != limits[n]["eligible"]
            or panel["count"] != limits[n]["proposals"]
            or rejected != {"imbalance": panel["count"] - len(entries)}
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


def check_stage(stock, root, n, panel, lookup, prior, block, depth):
    rows = block["rows"]
    cal = root["calibration"]
    if block["round"] != depth or type(block["round"]) is not int or not 0 <= depth <= DEPTH:
        raise ValueError("Skipped round")
    frontier = parents(prior) if depth else []
    if depth == 0:
        if block["menus"] or [identity(r) for r in rows] != panel["accepted"]:
            raise ValueError("Different initial pool")
    else:
        if not frontier:
            raise ValueError("No eligible parents")
        s.inspect_streams(block["menus"], [(v["ancestor"], v) for v in frontier], rows)
    required = set(FIELDS) | {"k_A2", "margin", "ancestor"}
    for row in rows:
        geometry(row)
        h, p = row["carbon_sha256"], row["parent"]
        if h in lookup or p not in lookup:
            raise ValueError("Repeated or unreachable layout")
        child = change(stock, lookup[p], row, n, not depth)
        k = row["k_A2"]
        if encode(row["margin"]) != encode(e.margin(cal, k)):
            raise ValueError("Different signed margin")
        if not depth:
            if set(row) != required or row["ancestor"] != h:
                raise ValueError("Different first generation")
        else:
            j = row["stream"]
            if type(j) is not int or not 0 <= j < len(frontier):
                raise ValueError("Wrong stream")
            origin = frontier[j]
            work = row["lower"]
            if (
                set(row) != required | {"lower", "estimate", "stream", "rank"}
                or row["ancestor"] != origin["ancestor"]
                or p != origin["carbon_sha256"]
                or type(row["estimate"]) is not int
                or row["estimate"] != s.project(cal, work)
                or k is not None
                and any(b > 1 / t + 1e-10 for b, t in zip(work, k, strict=True))
            ):
                raise ValueError("Different bound or parent")
        lookup[h] = child


def evaluate_panel(stock, root, n, panel, stages):
    if not 1 <= len(stages) <= DEPTH + 1:
        raise ValueError("Bad stage count")
    start = root["root"]
    found = {start["carbon_sha256"]: frozenset(start["removed"])}
    prior = []
    pool = []
    locations = {}
    trace = []
    for i, block in enumerate(stages):
        check_stage(stock, root, n, panel, found, prior, block, i)
        prior = block["rows"]
        pool.extend(prior)
        for j, row in enumerate(prior):
            locations[row["carbon_sha256"]] = [i, j]
        leading = best(prior)
        trace.append(
            dict(
                tried=len(prior),
                solved=sum(r["k_A2"] is not None for r in prior),
                ancestors=len({r["ancestor"] for r in prior}),
                margin=leading[0]["margin"] if leading else None,
                champion=leading[0]["carbon_sha256"] if leading else None,
            )
        )
    if len(stages) <= DEPTH and best(prior):
        raise ValueError("Search ended early")
    calibration = root["calibration"]
    allowed = [r for r in pool if promptable(calibration, r["k_A2"])]
    group = best(allowed, KEEP)
    if not group or not best(stages[0]["rows"]):
        raise ValueError("Need a solved initial wheel and a finalist")
    initial = best(stages[0]["rows"])[0]
    if ranking(group[0]) > ranking(initial):
        raise ValueError("Top spring choice outside the forecast range")
    jobs = {}

    def candidate(row):
        h = row["carbon_sha256"]
        name = "second-" + h[:12]
        ids = sorted(found[h])
        case = dict(
            carbon_sha256=h,
            removed=ids,
            loss=n,
            mass_mDa=formula(n)[-1],
            caps=row["caps"],
            center_change_A=row["center_change_A"],
            ancestor=row["ancestor"],
            visit=locations[h],
            novel=stock.witness(ids),
            k_A2=row["k_A2"],
            margin=row["margin"],
            angles_mdeg=predictions(calibration, row["k_A2"]),
        )
        if jobs.setdefault(name, case) != case:
            raise ValueError("Colliding wheel names")
        return name

    summary = dict(
        loss=n,
        mass_mDa=formula(n)[-1],
        rounds=len(stages) - 1,
        trials=len(pool),
        solved=sum(v["solved"] for v in trace),
        promptable=len(allowed),
        trace=trace,
        finalists=[candidate(row) for row in group],
        initial=candidate(initial),
        ancestors=len({r["ancestor"] for r in group}),
    )
    return summary, jobs, locations


def review(pin, book, stock, roots, data):
    if set(data) != set(book["panels"]):
        raise ValueError("Missing budget")
    panels, jobs, used = {}, {}, set()
    for start, n in groups():
        label = key(start, n)
        summary, cases, seen = evaluate_panel(
            stock, roots[start], n, book["panels"][label], data[label]
        )
        if jobs.keys() & cases.keys() or used.intersection(seen):
            raise ValueError("Drawing assigned to multiple masses")
        used.update(seen)
        jobs.update(cases)
        panels[label] = summary
    return dict(
        version="second-split-search-1",
        protocol=PIN,
        menus=pin,
        source=book["source"],
        traversals=2,
        unique=len(used),
        trials=sum(g["trials"] for g in panels.values()),
        solved=sum(g["solved"] for g in panels.values()),
        panels=panels,
        jobs=jobs,
    )


def locked(pin):
    report = read(SEARCH, pin, SIZE)
    book, stock, roots = prepared(report["menus"])
    data = read(RAW, report["archive"], LIMIT, True)
    summary = review(report["menus"], book, stock, roots, data)
    if encode(dict(summary, archive=report["archive"])) != SEARCH.read_bytes():
        raise ValueError("Different recovered second split finalists")
    return report
