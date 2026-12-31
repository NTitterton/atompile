"""Study mass-limited balanced cuts and forecast signed tests without a simulator.

The questions and inputs contain no targets. A wheel is the unit of evaluation.
Its four permutations of eight physical tests must stay together.
"""

from __future__ import annotations

from itertools import islice

import numpy as np

from . import cut_recipe as recipe
from . import load_tables as joined
from . import sign_results as metrics

c, p = metrics.c, metrics.p
rank, rule, force = p.rank, p.rank.rule, p.rank.rule.service
NAME = "balanced-cuts"
DIRECTORY = joined.root(NAME)
PLANS = dict(
    first="rules-four-cuts",
    sweep="rules-all-cuts",
    rules="rules-eight-signs",
    fixture="trim-service-plan",
    recipe="cut-recipe",
    panel="four-cuts-list",
    choices="four-cuts-choices",
    rankings="all-cuts-ranks",
    **{k: k for k in p.SOURCES},
    examples="sign-examples",
    prompts="sign-tokens",
    fit="sign-fit",
    predictions="sign-predictions",
    forces="all-cuts",
    result="eight-signs",
)
ROLES = ("forecaster", "inspector")
LABELS, SHIFTS = p.LABELS, p.SHIFTS
PARTS = {"nominated": p.COUNTS[-1], "fresh": p.TEST}
WHEELS = sum(PARTS.values())
SIZES = dict(
    rotors=dict(geometry=2),
    cuts=dict(geometry=1),
    drawings=dict(geometry=sum(v[3] for v in rule.GROUPS.values())),
    rankings=dict(geometry=WHEELS * len(rank.PLAYERS)),
    training=dict(train=p.N),
    inputs=dict(test=p.TEST),
    questions={k: p.SIZE for k in ROLES},
    trials=PARTS,
    loads={k: v * p.COLS for k, v in PARTS.items()},
    readouts=dict(test=p.SIZE * len(c.order(False))),
    decisions=dict(forecaster=p.TEST * 17, inspector=p.TEST * 12),
    plans=dict(settings=len(PLANS)),
)


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need a trusted Balanced Cuts manifest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != SIZES:
        raise ValueError("Different Balanced Cuts table sizes")
    return db


def geometry(db):
    (cut,) = joined.rows(db, "cuts", "geometry")
    if set(cut) != {"sha256", "content"} or cut["sha256"] != recipe.PIN:
        raise ValueError("Need the Move 42 recipe")
    return recipe.from_tables(db, recipe.parse(cut["content"].encode()))


def drawings(panel, jobs, lab):
    """Include every imbalance rejection. Never turn a rejected proposal into a failed load."""
    f = panel["features"]
    chains = tuple(tuple(q[1]) for q in f["chains"])
    if (
        lab.chains != chains
        or set(lab.references) != set(jobs)
        or rule.edge.stamp(list(lab.base)) != f["carbon_sha256"]
        or panel["summary"] != rule.summary(panel["drawings"])
    ):
        raise ValueError("Different paths, parent or eligibility counts")
    for group, desc in rule.GROUPS.items():
        expected = rule.choices(chains, f["conflicts"], group)
        for ids, row in zip(expected, panel["drawings"][group], strict=True):
            name = rank.name(group, ids)
            valid = name in jobs
            if row["paths"] != list(ids) or row["status"] != ("eligible" if valid else "imbalance"):
                raise ValueError("Changed proposal or balance test")
            if valid:
                job = jobs[name]
                if (
                    job["carbon_sha256"] != row["carbon_sha256"]
                    or rule.edge.stamp(lab.removed(name)) != row["carbon_sha256"]
                    or job["paths"] != row["paths"]
                    or job["group"] != group
                    or not row["k_A2"]
                ):
                    raise ValueError("Changed balanced drawing")
            elif set(row) != {"paths", "status"}:
                raise ValueError("Unexpected result on an imbalanced proposal")
            yield dict(
                gear=name,
                group=group,
                paths=row["paths"],
                mass_mDa=desc[-1],
                status=row["status"],
                nominated=valid and jobs[name]["nominated"],
                carbon_sha256=row.get("carbon_sha256"),
                follower_sha256=lab.references.get(name),
                caps=row.get("caps"),
                center_change_A=row.get("center_change_A"),
                k_A2=row.get("k_A2"),
                margin=row.get("margin"),
            )


def rankings(plan):
    for group in rank.COUNTS:
        for player in rank.PLAYERS:
            line = plan["ranks"][group][player]
            for i, (name, score) in enumerate(zip(line["order"], line["scores"], strict=True), 1):
                yield dict(group=group, player=player, position=i, gear=name, score=score)


def recommend(db, group, player, budget):
    """First b drawings to inspect at exactly one mass. Reads no force measurements."""
    if (
        group not in rank.COUNTS
        or player not in rank.PLAYERS
        or type(budget) is not int
        or not 1 <= budget <= rank.COUNTS[group]
    ):
        raise ValueError("Choose a mass, ranking method and feasible budget")
    ordered = [
        row
        for row in joined.rows(db, "rankings", "geometry")
        if row["group"] == group and row["player"] == player
    ]
    names = [row["gear"] for row in ordered]
    if (
        len(ordered) != rank.COUNTS[group]
        or len(set(names)) != len(ordered)
        or any(
            q["position"] != i or not q["gear"].startswith(group + "-")
            for i, q in enumerate(ordered, 1)
        )
    ):
        raise ValueError("Incomplete ranking")
    return names[:budget]


def play(db, group, proposals):
    """Grade distinct proposals once, in order. Calling this function opens labels."""
    if group not in rank.COUNTS:
        raise ValueError("Unknown mass group")
    rows = list(islice(proposals, rank.COUNTS[group] + 1))
    if (
        not 1 <= len(rows) <= rank.COUNTS[group]
        or any(type(k) is not str or not k.startswith(group + "-") for k in rows)
        or len(set(rows)) != len(rows)
    ):
        raise ValueError("Expected different drawings from one mass group")
    scores = {k: {} for k in rows}
    for part in PARTS:
        for q in joined.rows(db, "loads", part):
            name = q["gear"]
            if name in scores:
                key = q["sign"]
                if key in scores[name] or key not in LABELS or type(q["passed"]) is not bool:
                    raise ValueError("Repeated or invalid load")
                scores[name][key] = q["passed"]
    if any(set(v) != set(LABELS) for v in scores.values()):
        raise ValueError("Expected eligible drawings with eight signed tests each")
    observed = [
        dict(gear=k, passed=sum(v.values()), failed=[t for t in LABELS if not v[t]])
        for k, v in scores.items()
    ]
    best = max(x["passed"] for x in observed)
    return dict(
        mass_mDa=rule.GROUPS[group][-1],
        budget=len(rows),
        best=best,
        winners=[x["gear"] for x in observed if x["passed"] == best],
        complete=sum(x["passed"] == p.COLS for x in observed),
        trials=observed,
    )


def training(board):
    for i, row in enumerate(board["training"]):
        yield dict(
            id=i, source=row["source"], gear=row["name"], **row["inputs"], targets=row["targets"]
        )


def inputs(board):
    for i, row in enumerate(board["evaluation"]):
        yield dict(
            id=i,
            gear=row["name"],
            group=row["group"],
            carbon_sha256=row["carbon_sha256"],
            **row["inputs"],
        )


def ident(role, i, shift):
    return f"sign-{role}-{i:03d}-{shift}"


def question(role, x, i, shift):
    points = "\n".join(f"{LABELS[j]} {x['estimate_udeg'][j]:05d}" for j in p.sequence(shift))
    intro = (
        f"H16 gear. Pair mass {x['mass_mDa']:09d} mDa. Torque {x['nominal_pN_nm']:04d} pN nm. Separate static tests.\n"
        "Each signed load must settle without damage, twist 20000 through 40000 millionths of a degree in that direction and recover on release.\n"
        f"Spring estimates in millionths of a degree by signed tooth pair\n{points}\n"
    )
    prompt = {
        "forecaster": "Estimate the probability that each test passes. Give eight probabilities between 0 and 1 in the order shown.",
        "inspector": "A forecaster sees the same inputs. Which test will have the largest squared probability error? Assign eight nonnegative inspection weights in the order shown. They must sum to one.",
    }
    return dict(id=ident(role, i, shift), prompt=intro + prompt[role])


def questions(role, board):
    if role not in ROLES:
        raise ValueError("Expected forecaster or inspector")
    for i, x in enumerate(board["evaluation"]):
        for shift in SHIFTS:
            yield question(role, x["inputs"], i, shift)


def loads(results):
    for name, record in sorted(results.items()):
        p.outcome(record)
        for key in LABELS:
            q = record["directions"][key]
            yield dict(
                gear=name,
                sign=key,
                mass_mDa=record["mass_mDa"],
                signed_pN_nm=q["load"],
                actual_pN_nm=q["actual_pN_nm"],
                estimate_mdeg=q["estimate_mdeg"],
                along_mdeg=q["along_mdeg"],
                status=q["status"],
                valid=q["valid"],
                returns=q["returns"],
                passed=q["passed"],
            )


def readouts(raw):
    for name, block in c.unpack(raw).items():
        for i, row in enumerate(block):
            yield dict(
                player=name, id=i // len(SHIFTS), shift=SHIFTS[i % len(SHIFTS)], logits=row.tolist()
            )


def decisions(board, raw):
    for role, values in zip(ROLES, c.forecasts(board, raw)[:2], strict=True):
        yield (
            role,
            [
                dict(player=name, id=i, gear=wheel["name"], values=row.tolist())
                for name, block in sorted(values.items())
                for i, (wheel, row) in enumerate(zip(board["evaluation"], block, strict=True))
            ],
        )


def recover(db):
    """Reassemble exact binary32 readouts in their original context order."""
    buf = {k: np.empty((p.SIZE, p.COLS * 2), dtype="<f4") for k in c.order(False)}
    rows = joined.rows(db, "readouts", "test")
    for key, block in buf.items():
        for i in range(p.SIZE):
            r = next(rows, None)
            if (
                not r
                or r["player"] != key
                or r["id"] != i // len(SHIFTS)
                or r["shift"] != SHIFTS[i % len(SHIFTS)]
                or len(r["logits"]) != p.COLS * 2
            ):
                raise ValueError("Missing or reassigned model score")
            block[i, :] = r["logits"]
    if next(rows, None) is not None:
        raise ValueError("Surplus model score")
    a = c.CONTEXTS[0]
    return {
        str(j): c.pack({k: v[s] for k, v in buf.items()}, j)
        for j, s in enumerate((slice(0, a), slice(a, None)))
    }


def replay(db):
    from . import cut_replay

    return cut_replay.run(db)
