"""A two-carbon restoration and three exchanges around a measured static miss."""

from __future__ import annotations

from pathlib import Path

from . import second_loads as prior
from .fetch import digest

s = prior.s
e, encode, stamp, read = s.e, s.encode, s.stamp, s.read
valid_hash = s.valid_hash
predictions, promptable, best = s.predictions, s.promptable, s.best

PIN = "211a5509a6a819e73486becc7a70f607def8f3e18837760c9e47bc0a20a8dded"
CONFIG = Path("configs/two-atoms.json")
MENU = Path("reports/two-atoms-menus.json")
SEARCH = Path("reports/two-atoms-search.json")
RAW = SEARCH.with_suffix(".json.gz")
QUESTIONS = Path("reports/refill-ballot-prompts.json")
CHOICES = Path("reports/refill-ballot.json")
RESULT = Path("reports/two-atoms.json")
START = "second-09572b9533b3"
GROUPS = ("restore", "add-1", "add-2", "add-3")
KEEP = 12
SIZE, LIMIT = s.SIZE, s.LIMIT
NET = dict(zip(GROUPS, (2, 1, 2, 3), strict=True))
TOTALS = dict(zip(GROUPS, ((31, 31), (62, 41), (163, 123), (62, 48)), strict=True))


def formula(group):
    """Follower C, H, C-C bonds and total pair mass in mDa."""
    if type(group) is not str or group not in GROUPS:
        raise ValueError("Unknown repair group")
    n = NET[group]
    h = 3502 + 2 * int(group == "restore")
    c = 6578 + n
    return c, h, (4 * c - h) // 2, 121861998 + 12011 * n + 1008 * (h - 3502)


def settings():
    doc = read(CONFIG, PIN, 24000)
    if (
        doc["version"] != "two-atoms-1"
        or doc["start"]["name"] != START
        or tuple(doc["groups_order"]) != GROUPS
        or doc["keep"] != KEEP
        or doc["groups"] != {k: [NET[k], *formula(k), *TOTALS[k]] for k in GROUPS}
        or doc["conditions"]["torque_pN_nm"] != e.cut.TORQUE
        or any(
            Path(f).is_symlink() or not Path(f).is_file() or digest(Path(f)) != v
            for f, v in doc["sources"].items()
        )
    ):
        raise ValueError("Recheck the original shapes, forecasts and measurements")
    return doc


def inputs():
    cfg = settings()
    files = cfg["sources"]
    doc = read(s.RESULT, files[str(s.RESULT)], SIZE)
    picks = read(s.CHOICES, files[str(s.CHOICES)], prior.contest.t.LIMIT)
    previous = read(s.SEARCH, files[str(s.SEARCH)], SIZE)
    archive = read(s.RAW, files[str(s.RAW)], LIMIT, True)
    seen = [r["carbon_sha256"] for blocks in archive.values() for x in blocks for r in x["rows"]]
    w = doc["drawings"][START]
    job = doc["jobs"][START]
    record = doc["results"][START]
    grades = doc["decision"]
    known = sorted(v["carbon_sha256"] for v in doc["drawings"].values())
    if (
        doc["protocol"] != s.PIN
        or doc["picks"] != files[str(s.CHOICES)]
        or doc["search"] != files[str(s.SEARCH)]
        or doc["raw"] != files[str(s.RESULT.with_suffix(".json.gz"))]
        or previous["archive"] != files[str(s.RAW)]
        or job != previous["jobs"][START]
        or len(set(seen)) != len(seen)
        or len(seen) != previous["unique"]
        or not set(known) <= set(seen)
        or doc["tickets"] != picks["tickets"]
        or set(picks["jobs"]) != set(doc["jobs"])
        or len(known) != 13
        or grades != prior.grade(doc, doc["drawings"], doc["results"])
        or grades["selected"] != START
        or not grades["diagnostic"]
        or grades["all_eight"]
        or any(w[k] != v for k, v in cfg["start"].items())
        or w["mass_mDa"] != 121861998
        or w["follower_atoms"] != 6578 + 3502
        or job["loss"] != 10
        or w["removed"] != sorted(set(w["removed"]))
    ):
        raise ValueError("Parent not the registered measured miss")
    q = grades["by_design"][START]
    angles = {k: record["directions"][k]["along_mdeg"] for k in e.TAGS}
    if (
        q["returned"] != 8
        or q["valid"] != 8
        or q["successes"] != 6
        or {k for k, a in angles.items() if a > 40} != {"26+", "26-"}
        or min(angles.values()) < 20
        or record["nominal_pN_nm"] != 1070
        or doc["nominal_pN_nm"] != 1070
    ):
        raise ValueError("Wrong signed failure")
    stock = e.stock()
    if not stock.witness(w["removed"]) or len(w["removed"]) != len(stock.original) + 35:
        raise ValueError("Original edits missing")
    calibration = dict(k_A2=job["k_A2"], angles_mdeg=angles)
    return stock, {START: dict(root=w, calibration=calibration, known=known, previous=set(seen))}


def change(stock, root, group, row):
    """Check the carbon edit before building coordinates. Atom indices refer to stock."""
    formula(group)
    base = root["root"]
    ids = frozenset(base["removed"])
    delete, gap = row["remove"], row["fill"]
    if (
        not isinstance(delete, list)
        or not isinstance(gap, list)
        or (group == "restore") != (not delete)
        or not 2 <= len(gap) <= 10
        or (delete and not 2 <= len(delete) <= 10)
        or len(gap) - len(delete) != NET[group]
        or any(type(v) is not int or v < 0 for v in delete + gap)
        or delete != sorted(set(delete))
        or gap != sorted(set(gap))
        or not set(gap) <= ids
        or ids.intersection(delete)
    ):
        raise ValueError("Invalid path exchange")
    child = sorted(ids.difference(gap).union(delete))
    h = e.cut.edge.stamp(child)
    if (
        len(child) != len(stock.original) + 35 - NET[group]
        or not stock.witness(child)
        or row["parent"] != base["carbon_sha256"]
        or row["carbon_sha256"] != h
        or h in root["known"]
        or row["seen_spring"] is not (h in root["previous"])
        or type(row["caps"]) is not int
        or not 0 < row["caps"] <= formula(group)[1]
        or type(row["center_change_A"]) is not float
        or not 0 <= row["center_change_A"] <= 0.05
    ):
        raise ValueError("Reassigned carbon, prior measurement or wrong balance")
    return child


def prepared(pin):
    stock, roots = inputs()
    book = read(MENU, pin, SIZE)
    if (
        book["protocol"] != PIN
        or book["version"] != "two-atoms-menus-1"
        or not book["source"]
        or any(not valid_hash(v) for v in book["source"].values())
        or set(book["panels"]) != set(GROUPS)
    ):
        raise ValueError("Different menu")
    root = roots[START]
    seen = set()
    for k in GROUPS:
        p = book["panels"][k]
        rows = p["accepted"]
        rejected = p["rejections"]
        if (
            p["start"] != root["root"]["carbon_sha256"]
            or p["formula"] != list(formula(k))
            or (p["count"], len(rows)) != TOTALS[k]
            or not valid_hash(p["menu"])
            or p["count"] != len(rows) + sum(rejected.values())
            or any(
                q not in ("imbalance", "measured") or type(v) is not int or v < 1
                for q, v in rejected.items()
            )
            or rejected.get("measured", 0) != int(k == "add-3")
            or rows != sorted(rows, key=lambda r: (r["remove"], r["fill"]))
        ):
            raise ValueError("Different count or repair order")
        for r in rows:
            change(stock, root, k, r)
            if r["carbon_sha256"] in seen:
                raise ValueError("Duplicate wheel")
            seen.add(r["carbon_sha256"])
    return book, stock, roots


def evaluate_panel(stock, root, k, panel, records):
    candidates = []
    lookup = {}
    cal = root["calibration"]
    for i, (a, r) in enumerate(zip(panel["accepted"], records, strict=True)):
        ids = change(stock, root, k, a)
        h = a["carbon_sha256"]
        if (
            set(r) != {"carbon_sha256", "k_A2", "margin"}
            or h != r["carbon_sha256"]
            or encode(e.margin(cal, r["k_A2"])) != encode(r["margin"])
            or h in lookup
        ):
            raise ValueError("Different estimate or drawing")
        lookup[h] = (a, ids, i)
        if promptable(cal, r["k_A2"]):
            candidates.append(r)
    top = best(candidates, KEEP)
    if len(top) != KEEP:
        raise ValueError("Need twelve eligible choices")
    jobs = {}

    def save(r):
        h = r["carbon_sha256"]
        a, ids, i = lookup[h]
        name = "refill-" + h[:12]
        z = dict(
            group=k,
            carbon_sha256=h,
            removed=ids,
            net=NET[k],
            mass_mDa=formula(k)[-1],
            caps=a["caps"],
            center_change_A=a["center_change_A"],
            visit=i,
            novel=stock.witness(ids),
            k_A2=r["k_A2"],
            margin=r["margin"],
            angles_mdeg=predictions(cal, r["k_A2"]),
            seen_spring=a["seen_spring"],
        )
        if jobs.setdefault(name, z) != z:
            raise ValueError("Ambiguous name")
        return name

    finalists = [save(r) for r in top]
    full = [save(r) for r in records] if k == "restore" else []
    summary = dict(
        mass_mDa=formula(k)[-1],
        trials=len(records),
        solved=sum(r["k_A2"] is not None for r in records),
        promptable=len(candidates),
        overlap=sum(a["seen_spring"] for a in panel["accepted"]),
        inside=sum(r["margin"] >= 0 for r in candidates),
        finalists=finalists,
        complete=full,
    )
    return summary, jobs


def review(pin, book, stock, roots, data):
    if set(data) != set(GROUPS):
        raise ValueError("Missing group")
    panels, jobs = {}, {}
    for k in GROUPS:
        panels[k], pool = evaluate_panel(stock, roots[START], k, book["panels"][k], data[k])
        if pool.keys() & jobs.keys():
            raise ValueError("Multiple compositions per name")
        jobs.update(pool)
    unique = len({r["carbon_sha256"] for items in data.values() for r in items})
    return dict(
        version="two-atoms-search-1",
        protocol=PIN,
        menus=pin,
        source=book["source"],
        traversals=2,
        unique=unique,
        trials=sum(r["trials"] for r in panels.values()),
        solved=sum(r["solved"] for r in panels.values()),
        panels=panels,
        jobs=jobs,
    )


def locked(pin):
    report = read(SEARCH, pin, SIZE)
    book, stock, roots = prepared(report["menus"])
    data = read(RAW, report["archive"], LIMIT, True)
    summary = review(report["menus"], book, stock, roots, data)
    if encode(dict(summary, archive=report["archive"])) != SEARCH.read_bytes():
        raise ValueError("Different recovered repair finalists")
    return report
