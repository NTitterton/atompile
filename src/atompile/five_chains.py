"""Compare every whole-chain subset of a fixed reinforcement."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from . import reinforce as r

ORDER = "ABCDE"


def masks():
    for bits in range(1 << len(ORDER)):
        yield "".join(s if bits & (1 << i) else "-" for i, s in enumerate(ORDER))


def identify(history, parent, study, lightest):
    """Check that the sites actually came from the recorded winning path."""
    start = history["start"]
    chains = []
    trial = start
    if start != parent:
        raise ValueError("Different start")
    for step in history[study["branch"]][: study["steps"]]:
        k = step["winner"]
        if (
            step["start"] != trial["carbon_sha256"]
            or type(k) is not int
            or not 0 <= k < len(step["solves"])
        ):
            raise ValueError("Missing selected move")
        entry = step["solves"][k]
        move = entry["move"]
        if move["remove"]:
            raise ValueError("Unexpected exchange")
        trial = r.apply(trial, move)
        if trial["carbon_sha256"] != entry["carbon_sha256"]:
            raise ValueError("Changed pathway")
        chains.extend(move["fill"])
    if (
        tuple(study["chains"]) != tuple(ORDER)
        or list(study["chains"].values()) != chains
        or trial != lightest
    ):
        raise ValueError("Unexpected repair")
    return chains


def subset(start, chains, tag):
    """Rebuild the final deletion set. Intermediate masks need not balance."""
    if tag not in set(masks()) or len(chains) != len(ORDER):
        raise ValueError("Wrong mask or chain inventory")
    body = start
    for letter, chain in zip(tag, chains, strict=True):
        if letter != "-":
            body = r.apply(body, dict(fill=[chain], remove=[], added_mDa=r.deltas([], [chain])[-1]))
    return body


def matched(rows, i):
    """All 16 pairs, sorted by mask. Use complete pairs for the contrast."""
    samples = {}
    counts = Counter()
    lower = upper = 0
    for before in masks():
        if before[i] != "-":
            continue
        after = before[:i] + ORDER[i] + before[i + 1 :]
        a, b = rows[before], rows[after]
        if "excluded" in (a["status"], b["status"]):
            counts["infeasible"] += 1
        elif "unresolved" in (a["status"], b["status"]):
            counts["unresolved"] += 1
        else:
            change = b["maximum_mdeg"] - a["maximum_mdeg"]
            samples[before] = dict(after=after, change_mdeg=change)
            counts["smaller" if change < 0 else "greater" if change > 0 else "equal"] += 1
            lower += a["status"] == "failed" and b["status"] == "passed"
            upper += a["status"] == "passed" and b["status"] == "failed"
    values = [q["change_mdeg"] for q in samples.values()]
    return dict(
        comparable=len(values),
        infeasible=counts["infeasible"],
        unresolved=counts["unresolved"],
        smaller=counts["smaller"],
        greater=counts["greater"],
        equal=counts["equal"],
        gained_pass=lower,
        lost_pass=upper,
        median_change_mdeg=median(values) if values else None,
        pairs=samples,
    )


def scores(plan, judgments):
    if set(judgments) != set(plan["finalists"]):
        raise ValueError("Incomplete measurements")
    rows = {}
    masses = defaultdict(list)
    seen = set()
    for tag in masks():
        if tag in plan["excluded"]:
            rows[tag] = dict(status="excluded", reason=plan["excluded"][tag])
            continue
        uid = plan["masks"][tag]
        if uid in seen:
            raise ValueError("Duplicate drawing")
        seen.add(uid)
        body = plan["finalists"][uid]["body"]
        q = judgments[uid]
        status = q["status"]
        if uid != body["carbon_sha256"] or status not in ("passed", "failed", "unresolved"):
            raise ValueError("Unexpected grade")
        angles = None
        if status != "unresolved":
            angles = [abs(x) for x in q["loaded_mdeg"]]
            if len(angles) != 4:
                raise ValueError("Expected both cycles")
        mass = body["pair_mDa"]
        rows[tag] = dict(
            status=status,
            carbon_sha256=uid,
            pair_mDa=mass,
            maximum_mdeg=None if angles is None else max(angles),
            minimum_mdeg=None if angles is None else min(angles),
        )
        masses[mass].append(tag)
    if seen != set(judgments) or rows[ORDER]["status"] != "passed":
        raise ValueError("Wrong or missing control")
    winners = [k for k, v in rows.items() if v["status"] == "passed"]
    best = min(rows[k]["pair_mDa"] for k in winners)
    groups = [
        dict(pair_mDa=m, masks=group, status=dict(Counter(rows[k]["status"] for k in group)))
        for m, group in sorted(masses.items())
    ]
    return dict(
        drawings=rows,
        status=dict(Counter(q["status"] for q in rows.values())),
        by_mass=groups,
        lightest=[k for k in winners if rows[k]["pair_mDa"] == best],
        minimum_mDa=best,
        saving_mDa=rows[ORDER]["pair_mDa"] - best,
        insertions={letter: matched(rows, i) for i, letter in enumerate(ORDER)},
    )
