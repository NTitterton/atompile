"""Account for every subset of the changed teeth on four selected rims."""

from __future__ import annotations

import json
from itertools import permutations
from math import factorial
from pathlib import Path

from . import eight_results as moves
from . import flexible_finals as poses
from . import rim_survey as survey
from .fetch import digest

f, d = moves.f, moves.d
CFG = Path("configs/restore-symmetry.json")
PIN = "4a015609d5c871e6a2e0beb7a14648781c8fd764461a398aa4f294341fa0bbbe"
PLAN = Path("reports/restore-symmetry-plan.json")
RESULT = Path("reports/restore-symmetry.json")
RAW = d.archive(RESULT)
REF = d.REFERENCE
UNIT = moves.JOINT
N = f.N
STEPS = f.PANELS["fine"]
ROLES = poses.ROLES
LIMIT = 2_000_000
VERSION = "restore-symmetry-1"


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed tooth comparison")
    doc = json.loads(CFG.read_bytes())
    if (
        doc["version"] != VERSION
        or doc["origin"] != REF
        or doc["starts"] != N
        or tuple(doc["steps"]) != STEPS
        or doc["brakes"] != f.score.WIDTH
        or doc["credit_unit"] != UNIT
        or set(doc["roles"]) != set(ROLES)
        or doc["control"] != [REF, doc["roles"]["league"]]
    ):
        raise ValueError("Different gearing, credit or attribution panel")
    for key, sha in doc["sources"].items():
        p = Path(key)
        if p.is_symlink() or not p.is_file() or digest(p) != sha:
            raise ValueError("Different input " + key)
    return doc


def family(word):
    """The least significant bit controls the first changed site in ascending order."""
    poses.wheel(word)
    sites = [i for i, v in enumerate(word) if v != "0"]
    if not 1 <= len(sites) <= 6:
        raise ValueError("Need one to six nonzero teeth")
    members = []
    for mask in range(1 << len(sites)):
        wheel = list(REF)
        for j, i in enumerate(sites):
            if mask & (1 << j):
                wheel[i] = word[i]
        members.append("".join(wheel))
    return dict(final=word, sites=sites, wheels=members)


def arms(cfg):
    refs = cfg["sources"]
    two = d.read(survey.previous.OUT, refs[str(survey.previous.OUT)])
    eight = moves.locked(refs[str(f.e.RESULTS)])
    plan = d.read(poses.PLAN, refs[str(poses.PLAN)])
    roles = poses.nominations(two["nominations"], eight["nominations"])
    if (
        roles != cfg["roles"]
        or roles != plan["roles"]
        or plan["two"] != refs[str(survey.previous.OUT)]
        or plan["eight"] != refs[str(f.e.RESULTS)]
        or plan["protocol"] != poses.PIN
        or two["nominations"] != survey.settings()["previous"]
    ):
        raise ValueError("Changed nomination or orientation")
    return {k: family(roles[k]) for k in ROLES}


def inventory(cfg, groups, old, rims):
    """Reuse only identical oriented drawings. Both histories must agree where they overlap."""
    if groups != {k: family(w) for k, w in cfg["roles"].items()} or set(groups) != set(ROLES):
        raise ValueError("Changed subset or role")
    words = sorted({w for arm in groups.values() for w in arm["wheels"]})
    reused = {}
    sources = {}
    for w in words:
        entries = {k: table[w] for k, table in (("survey", old), ("rims", rims)) if w in table}
        sources[w] = list(entries)
        if entries:
            if len(set(map(d.stamp, entries.values()))) != 1:
                raise ValueError("Different measured trajectories on the same drawing")
            reused[w] = next(iter(entries.values()))
    controls = cfg["control"]
    if controls != [REF, groups["league"]["final"]] or not set(controls) <= set(reused):
        raise ValueError("Missing registered control")
    new = sorted(set(words) - set(reused))
    queue = [*controls, *new]
    stats = dict(
        roles=len(groups),
        members=sum(len(v["wheels"]) for v in groups.values()),
        wheels=len(words),
        survey=len(set(words) & set(old)),
        rims=len(set(words) & set(rims)),
        shared=len(set(words) & set(old) & set(rims)),
        reused=len(reused),
        fresh=len(new),
        controls=len(controls),
        launches_per_order=len(queue) * N * len(STEPS) * f.score.WIDTH,
    )
    if stats != cfg["counts"]:
        raise ValueError("Changed number of repairs or launch requests")
    plan = dict(
        version=VERSION,
        protocol=PIN,
        groups=groups,
        sources=sources,
        inputs=d.stamp(reused),
        words=words,
        queue=queue,
        counts=stats,
        controls=controls,
    )
    return plan, reused


def pack(rows, wanted):
    return {
        w: {k: v.pack() for k, v in values.items()} for w, values in rows.items() if w in wanted
    }


def history():
    cfg = settings()
    refs = cfg["sources"]
    groups = arms(cfg)
    wanted = {w for g in groups.values() for w in g["wheels"]}
    doc = survey.read(refs[str(survey.REPORT)])
    inputs = survey.settings()
    layout = d.read(survey.PLAN, doc["plan"])
    _, _, old = survey.inputs(inputs)
    raw = d.read(survey.RAW, doc["archive"], survey.LIMIT, packed=True)
    if d.stamp(raw) != doc["payload"]:
        raise ValueError("Different survey payload")
    first = pack(survey.merged(layout, raw, old), wanted)
    pin = refs[str(f.e.ANSWERS)]
    a, start = f.votes.locked(pin)
    fields, rows = f.read("fine", refs[str(f.e.FINE)], pin, a, start)
    if wanted.intersection(fields["layout"]["invalid"]):
        raise ValueError("Prior invalid geometry")
    return inventory(cfg, groups, first, pack(rows, wanted))


def locked(pin):
    plan = d.read(PLAN, pin)
    actual, old = history()
    if d.encode(plan) != d.encode(actual):
        raise ValueError("Different subset schedule")
    return plan, old


def merge(plan, prior, raw):
    """Check both freshly measured controls before retaining any new combination."""
    if (
        d.stamp(prior) != plan["inputs"]
        or set(raw) != set(plan["queue"])
        or set(prior) & set(raw) != set(plan["controls"])
        or any(d.encode(raw[w]) != d.encode(prior[w]) for w in plan["controls"])
    ):
        raise ValueError("Wrong fresh measurements or control changed")
    data = {**prior, **raw}
    if sorted(data) != plan["words"]:
        raise ValueError("Incomplete subset measurements")
    return data


def check_score(v):
    if type(v) is not dict or set(v) != {"robust", "mask", "credit", "score"}:
        raise ValueError("Expected one mask and work score")
    mask = v["mask"]
    if (
        type(mask) is not str
        or len(mask) != 32
        or any(x not in "0123456789abcdef" for x in mask)
        or type(v["robust"]) is not int
        or int(mask, 16).bit_count() != v["robust"]
        or type(v["credit"]) is not int
        or not 0 <= v["credit"] <= v["robust"] * (UNIT // N)
        or type(v["score"]) is not float
        or v["score"] != v["credit"] / UNIT
    ):
        raise ValueError("Invalid use of a starting state")


def change(before, after):
    left, right = int(before["mask"], 16), int(after["mask"], 16)
    return dict(
        gain=(right & ~left).bit_count(),
        loss=(left & ~right).bit_count(),
        robust=after["robust"] - before["robust"],
        credit=after["credit"] - before["credit"],
    )


def marginal(wheels, sites, values):
    """Weight each edge by the number of orders that cross it."""
    n = len(sites)
    all_bits = len(wheels) - 1
    results = []
    for i, site in enumerate(sites):
        flag = 1 << i
        totals = dict(gain=0, loss=0, robust=0, credit=0)
        ways = 0
        effects = []
        for bits, word in enumerate(wheels):
            if bits & flag:
                continue
            take = bits.bit_count()
            mass = factorial(take) * factorial(n - 1 - take)
            delta = change(values[word], values[wheels[bits | flag]])
            ways += mass
            for k in totals:
                totals[k] += mass * delta[k]
            effects.append(delta)
        if ways != factorial(n) or totals["gain"] - totals["loss"] != totals["robust"]:
            raise ValueError("Incomplete order weights")
        results.append(
            dict(
                site=site,
                cut=wheels[-1][site],
                sums=totals,
                orders=ways,
                alone=effects[0],
                last=effects[-1],
                remove=wheels[all_bits ^ flag],
                removal=change(values[wheels[-1]], values[wheels[all_bits ^ flag]]),
                ranges={
                    k: [min(v[k] for v in effects), max(v[k] for v in effects)]
                    for k in ("robust", "credit")
                },
            )
        )
    overall = change(values[wheels[0]], values[wheels[-1]])
    for name in ("robust", "credit"):
        if sum(v["sums"][name] for v in results) != overall[name] * factorial(n):
            raise ValueError("Contributions fail to recover the complete change")
    residue = {k: overall[k] - sum(v["alone"][k] for v in results) for k in ("robust", "credit")}
    return dict(overall=overall, sites=results, nonadditive=residue)


def paths(wheels, sites, values):
    counts = {kind: dict(count=0, example=None) for kind in ("counts", "matched")}
    for order in permutations(range(len(sites))):
        bits = 0
        retained = True
        for j in order:
            old = bits
            bits |= 1 << j
            delta = change(values[wheels[old]], values[wheels[bits]])
            if delta["robust"] < 0 or delta["credit"] < 0:
                break
            retained = retained and not delta["loss"]
        else:
            for kind, res in counts.items():
                if kind == "counts" or retained:
                    res["count"] += 1
                    if res["example"] is None:
                        res["example"] = [sites[i] for i in order]
    return dict(orders=factorial(len(sites)), **counts)


def explain(group, values):
    words = group["wheels"]
    sites = group["sites"]
    if family(group["final"]) != group:
        raise ValueError("Reordered or changed subset")
    for w in words:
        check_score(values[w])
    goal = values[words[-1]]

    def size(w):
        return len(w) - w.count("0")

    def order(w):
        return size(w), -values[w]["robust"], -values[w]["credit"], w

    candidates = sorted(
        (
            w
            for w in words[:-1]
            if values[w]["credit"] >= goal["credit"] and values[w]["robust"] >= goal["robust"]
        ),
        key=order,
    )
    matched = [w for w in candidates if not change(goal, values[w])["loss"]]
    best = min(words, key=lambda w: (-values[w]["robust"], -values[w]["credit"], size(w), w))
    return dict(
        full=words[-1],
        matched=matched,
        chosen=next(iter(matched), None),
        count_only=candidates,
        best=best,
        paths=paths(words, sites, values),
        **marginal(words, sites, values),
    )


def grade(plan, data):
    if plan["protocol"] != PIN or plan["version"] != VERSION:
        raise ValueError("Different study")
    old = {w: data[w] for w in plan["words"] if plan["sources"][w]}
    if d.stamp(old) != plan["inputs"]:
        raise ValueError("Reused measurements changed")
    rows = f.decode("fine", data, plan["words"])
    scores = moves.measure("fine", rows)
    groups = {k: explain(plan["groups"][k], scores) for k in ROLES}
    separate = {w: {k: v.summary() for k, v in table.items()} for w, table in rows.items()}
    return dict(
        decision=groups["league"]["chosen"] is not None,
        groups=groups,
        scores=scores,
        separate=separate,
        totals=f.totals("fine", rows),
        measured=plan["counts"]["launches_per_order"],
        repeated=plan["counts"]["launches_per_order"],
    )


def replay(pin):
    """Reconstruct every result using only the checkout and the published archive."""
    result = d.read(RESULT, pin)
    plan, prior = locked(result["plan"])
    data = d.read(RAW, result["archive"], LIMIT, packed=True)
    if (
        result["version"] != VERSION
        or result["protocol"] != PIN
        or result["study"] != digest(Path(__file__))
        or result["payload"] != d.stamp(data)
        or not set(plan["queue"]) <= set(data)
        or merge(plan, prior, {w: data[w] for w in plan["queue"]}) != data
    ):
        raise ValueError("Changed attribution or source")
    actual = grade(plan, data)
    if d.encode(actual) != d.encode(result["results"]):
        raise ValueError("Different attribution or score")
    return result
