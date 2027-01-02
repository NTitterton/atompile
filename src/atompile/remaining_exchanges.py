"""Complete the closed population of chain exchanges on one sub-121,900 Da design."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import refill_loads as original
from .fetch import digest

s = original.s
encode, stamp = s.encode, s.stamp
GROUPS = s.GROUPS[1:]
SIZES = dict(zip(GROUPS, (41, 123, 48), strict=True))
NEW = {g: n - 2 for g, n in SIZES.items()}
CONTROLS = ("refill-5a9399720afc", "refill-f7e359f0eb71")
SIGNS = tuple(original.labels.p.LABELS)
TEST_ORDER = ("26+", "26-", *(k for k in SIGNS if k not in original.WORST))
CONFIG = Path("configs/remaining-exchanges.json")
PIN = "bf14d0c70e6a37527a574d526a4a228010a75055c5d49db235fcd770c167f0bb"
PLAN = Path("reports/remaining-exchanges-plan.json")
RESULT = Path("reports/remaining-exchanges.json")
RAW = RESULT.with_suffix(".json.gz")
SIZE = 16_000_000
LIMIT = 48_000_000


def settings():
    doc = s.read(CONFIG, PIN, 28000)
    expected = {k: dict(pop=n, old=2, new=n - 2) for k, n in SIZES.items()}
    if (
        doc["version"] != "remaining-exchanges-1"
        or doc["groups"] != expected
        or doc["controls"] != list(CONTROLS)
        or doc["experiment"]["visits"] != 208 * 17
        or doc["experiment"]["torque_pN_nm"] != s.e.cut.TORQUE
        or doc["experiment"]["band_mdeg"] != [20, 40]
        or set(TEST_ORDER) != set(SIGNS)
        or len(TEST_ORDER) != 8
        or any(
            Path(f).is_symlink() or not Path(f).is_file() or digest(Path(f)) != p
            for f, p in doc["sources"].items()
        )
    ):
        raise ValueError("Use the registered selections, drawings and force rules")
    return doc


def earlier(sources):
    doc = s.read(s.RESULT, sources[str(s.RESULT)], s.SIZE)
    picks = original.panel(sources[str(s.QUESTIONS)], sources[str(s.CHOICES)])
    obs = s.read(s.RESULT.with_suffix(".json.gz"), doc["raw"], s.LIMIT, True)
    if (
        doc["version"] != "refill-loads-1"
        or doc["protocol"] != s.PIN
        or doc["raw"] != sources[str(s.RESULT) + ".gz"]
        or doc["search"] != sources[str(s.SEARCH)]
        or doc["menus"] != sources[str(s.MENU)]
        or any(
            encode(doc[k]) != encode(picks[k])
            for k in ("jobs", "plan", "picks", "tickets", "controls", "search")
        )
        or set(obs) != set(doc["jobs"])
        or len(obs) != 37
        or doc["decision"]["all_eight"]
        or doc["decision"]["selected"] is not None
        or encode(original.grade(picks, doc["drawings"], doc["results"])) != encode(doc["decision"])
    ):
        raise ValueError("Earlier force results or nominations changed")
    return doc, obs


def drawing(stock, root, group, index, edit, spring):
    """Reapply both parts of the edit before assigning a wheel to this study."""
    ids = s.change(stock, root, group, edit)
    h = edit["carbon_sha256"]
    cal = root["calibration"]
    k = spring["k_A2"]
    if (
        h != spring["carbon_sha256"]
        or h != s.e.cut.edge.stamp(ids)
        or k is None
        or s.e.margin(cal, k) != spring["margin"]
        or not stock.witness(ids)
    ):
        raise ValueError("Wrong spring result or unverified edit")
    return "refill-" + h[:12], dict(
        group=group,
        carbon_sha256=h,
        removed=ids,
        net=s.NET[group],
        mass_mDa=s.formula(group)[-1],
        caps=edit["caps"],
        center_change_A=edit["center_change_A"],
        visit=index,
        novel=stock.witness(ids),
        k_A2=k,
        margin=spring["margin"],
        angles_mdeg=s.predictions(cal, k),
        seen_spring=edit["seen_spring"],
    )


def partition(jobs, old):
    if (
        len(jobs) != 212
        or len(old) != 6
        or not set(CONTROLS) <= set(old) <= set(jobs)
        or Counter(x["group"] for x in jobs.values()) != SIZES
        or any(encode(jobs[n]) != encode(j) for n, j in old.items())
        or len({j["carbon_sha256"] for j in jobs.values()}) != 212
        or any(n != "refill-" + j["carbon_sha256"][:12] for n, j in jobs.items())
    ):
        raise ValueError("The six earlier exchanges must be a subset of this panel")
    new = sorted(set(jobs) - set(old))
    if Counter(jobs[n]["group"] for n in new) != NEW:
        raise ValueError("Two earlier wheels per mass are required")
    return new


def ordered(jobs):
    return {
        g: sorted(
            (k for k, j in jobs.items() if j["group"] == g),
            key=lambda k: (-jobs[k]["margin"], jobs[k]["carbon_sha256"]),
        )
        for g in GROUPS
    }


def prepare():
    docs = settings()["sources"]
    previous, obs = earlier(docs)
    book, stock, roots = s.prepared(docs[str(s.MENU)])
    raw = s.read(s.RAW, docs[str(s.RAW)], s.LIMIT, True)
    jobs = {}
    for group in GROUPS:
        block = book["panels"][group]
        for i, (edit, spring) in enumerate(zip(block["accepted"], raw[group], strict=True)):
            name, entry = drawing(stock, roots[s.START], group, i, edit, spring)
            if name in jobs:
                raise ValueError("Duplicate exchange")
            jobs[name] = entry
    known = {k: j for k, j in previous["jobs"].items() if j["group"] != "restore"}
    remaining = partition(jobs, known)
    batch = sorted(remaining + list(CONTROLS))
    plan = dict(
        version="remaining-exchanges-plan-1",
        protocol=PIN,
        search=docs[str(s.SEARCH)],
        previous=docs[str(s.RESULT)],
        votes=docs[str(s.CHOICES)],
        solver=previous["solver"],
        jobs=jobs,
        earlier=sorted(known),
        new=remaining,
        controls=list(CONTROLS),
        predicted=ordered(jobs),
        measure=batch,
        repeat=batch[::-1],
        states=len(batch) * 17,
    )
    return plan, previous, obs


def checked(plan, pin):
    if encode(plan) != PLAN.read_bytes() or digest(PLAN) != pin:
        raise ValueError("Exchange population or order changed")


def count(table, names):
    """Summarize unique wheels. Stopping after a miss here is only a replay."""
    causes = Counter()
    on_sign = {k: Counter() for k in SIGNS}
    failure = Counter()
    wheel_count = Counter()
    visits = 0
    for name in names:
        row = table[name]
        reasons = dict(zip(SIGNS, row["reasons"], strict=True))
        passed = {k for k, v in reasons.items() if v == "pass"}
        if (
            passed != set(row["labels"])
            or row["successes"] != len(passed)
            or row["passed"] is not (len(passed) == 8)
            or row["both"] is not set(original.WORST).issubset(passed)
        ):
            raise ValueError("Inconsistent signs or complete pass")
        for k, v in reasons.items():
            on_sign[k][v] += 1
            causes[v] += 1
        for k in TEST_ORDER:
            visits += 1
            if k not in passed:
                failure[k] += 1
                break
        wheel_count[str(len(passed))] += 1
    return dict(
        drawings=len(names),
        signed=8 * len(names),
        causes=dict(causes),
        by_sign={k: dict(v) for k, v in on_sign.items()},
        valid=sum(table[k]["valid"] for k in names),
        returned=sum(table[k]["returned"] for k in names),
        passes=causes["pass"],
        both=sum(table[k]["both"] for k in names),
        passed_26_positive=on_sign["26+"]["pass"],
        complete=wheel_count["8"],
        seven=wheel_count["7"],
        histogram=dict(wheel_count),
        first_failure=dict(failure),
        until_failure=visits,
    )


def order_diagnostics(table, predicted):
    if len(predicted) != len(set(predicted)) or not predicted:
        raise ValueError("Expected a nonempty ranking without duplicates")
    actual = original.selection({n: table[n] for n in predicted})
    ranks = {name: i + 1 for i, name in enumerate(actual)}
    spring = {name: i + 1 for i, name in enumerate(predicted)}
    attainable = {}
    for k in (1, 2, 4, 8, 12, 24, len(predicted)):
        if k > len(predicted):
            continue
        best = min(predicted[:k], key=ranks.__getitem__)
        attainable[str(k)] = dict(
            name=best,
            successes=table[best]["successes"],
            measured_rank=ranks[best],
            spring_rank=spring[best],
            complete=sum(table[n]["passed"] for n in predicted[:k]),
        )
    return dict(spring=spring, measured=ranks, attainable=attainable)


def grade(plan, table):
    jobs = plan["jobs"]
    new, known = plan["new"], plan["earlier"]
    if (
        set(table) != set(jobs)
        or len(known) != 6
        or known != sorted(set(known))
        or new != partition(jobs, {k: jobs[k] for k in known})
        or plan["predicted"] != ordered(jobs)
        or any(
            table[k]["mass_mDa"] != j["mass_mDa"] or table[k]["carbon_sha256"] != j["carbon_sha256"]
            for k, j in jobs.items()
        )
    ):
        raise ValueError("Incomplete exchange scores or inconsistent ranks")
    groups = {}
    for group, names in plan["predicted"].items():
        groups[group] = dict(
            all=count(table, names),
            new=count(table, [k for k in names if k in new]),
            earlier=count(table, [k for k in names if k in known]),
            ranks=order_diagnostics(table, names),
        )
    ranked = original.selection({n: table[n] for n in new})
    successes = [n for n in ranked if table[n]["passed"]]
    return dict(
        primary=bool(successes),
        selected=successes[0] if successes else None,
        all_eight=successes,
        new=count(table, new),
        earlier=count(table, known),
        all=count(table, sorted(jobs)),
        order=ranked,
        groups=groups,
        by_design=table,
    )


def controls(plan, previous, old, raw, drawings, results):
    expected = set(plan["measure"])
    if (
        list(CONTROLS) != plan["controls"]
        or plan["measure"] != sorted(set(plan["new"]) | set(CONTROLS))
        or plan["repeat"] != plan["measure"][::-1]
        or set(raw) != expected
        or set(drawings) != expected
        or set(results) != expected
    ):
        raise ValueError("Missing observation or wrong control assignment")
    for wheel in CONTROLS:
        if (
            old[wheel]["plan"] != previous["picks"]
            or encode(dict(raw[wheel], plan=previous["picks"])) != encode(old[wheel])
            or encode(drawings[wheel]) != encode(previous["drawings"][wheel])
            or encode(results[wheel]) != encode(previous["results"][wheel])
        ):
            raise ValueError("Different control load, release or geometry")


def compare(plan, previous, old, raw, drawings, results):
    controls(plan, previous, old, raw, drawings, results)
    table = {}
    for n, j in plan["jobs"].items():
        source = previous if n in plan["earlier"] else {"drawings": drawings, "results": results}
        table[n] = original.details(n, source["drawings"][n], j, source["results"][n])
        if n in plan["earlier"] and encode(table[n]) != encode(
            previous["decision"]["by_design"][n]
        ):
            raise ValueError("Changed historical grade")
    return grade(plan, table)
