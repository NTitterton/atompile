"""Mass-neutral transfers for two lighter-than-regular gears."""

from __future__ import annotations

import math

import numpy as np

from . import return_exchange as earlier
from . import service_loads as service
from . import single_choices as q
from . import trim_service as trim

game, task = q.api, q.task
RULES = "eb8a24d7840419fffd7b7014677cc90c98139cc4f448177dab4a87c917168dad"
PARENTS = ("both-34", "both-39")
MASSES = (122_294_479, 121_972_113)
COUNTS = (389, 357)
SHARED = 129
LEGAL = {"both-34": (167, 50), "both-39": (80, 34)}
METHODS = ("guided-league", "guided-direct", "prior", "estimate", "spring")
TORQUE = trim.MIDDLE
SEEDS = q.t.SEEDS


def check_rules(config, source):
    if (
        config["version"] != "trim-exchange-1"
        or config["parents"] != list(PARENTS)
        or config["mass_mDa"] != list(MASSES)
        or config["keys"] != [source["drawings"][k]["carbon_sha256"] for k in PARENTS]
        or config["limits_mDa"] != [trim.LIMITS["matched"], trim.LIMITS["small"]]
        or config["profile"] != 963
        or config["methods"] != list(METHODS)
        or config["possible"] != list(COUNTS)
        or config["excluded_training"] != SHARED
        or config["mass_matches"] != 0
        or tuple(config["seeds"]) != SEEDS
        or config["level"] != "middle"
        or config["directions"] != 8
        or config["load_pN_nm"] != TORQUE
        or source["nominal_pN_nm"] != TORQUE
    ):
        raise ValueError("Changed equal-mass assignment")
    for name, mass in zip(PARENTS, MASSES, strict=True):
        x = source["drawings"][name]
        if x["mass_mDa"] != mass or earlier.stamp(x["removed"]) != x["carbon_sha256"]:
            raise ValueError("Different starting drawing")


def inventory(config, source, plan):
    check_rules(config, source)
    if plan["rules"] != RULES or set(plan["cases"]) != set(PARENTS):
        raise ValueError("Changed inventory")
    used = {q["carbon_sha256"] for q in source["drawings"].values()}
    result = []
    for key, n in zip(PARENTS, COUNTS, strict=True):
        parent = source["drawings"][key]
        info = plan["cases"][key]
        row = info["row"]
        game.check(row)
        if (
            row["id"] != key
            or row["parent"] != parent["carbon_sha256"]
            or len(row["screen"]) != n
            or row["screen"].count("T") != SHARED
            or info["mass_mDa"] != parent["mass_mDa"]
            or info["follower_atoms"] != parent["follower_atoms"]
            or sum(info["composition"][:2]) != info["follower_atoms"]
            or (len(row["pairs"]), len(row["chains"])) != LEGAL[key]
            or row["screen"].count("B") != n - SHARED - LEGAL[key][0]
            or len(row["pairs"]) != len(info["children"])
        ):
            raise ValueError("Changed parent, training exclusion or legal pairs")
        for i, child in enumerate(info["children"]):
            deleted = game.edit(row, i, parent["removed"])
            uid = earlier.stamp(deleted)
            if child["carbon_sha256"] != uid or uid in used:
                raise ValueError("Repeated or unknown child")
            used.add(uid)
            ks = child["k_A2"]
            if ks is not None and (
                len(ks) != 4
                or any(type(v) is not float or not 0 < v < 10000 or round(v, 8) != v for v in ks)
            ):
                raise ValueError("Invalid spring estimate")
        result.append(row)
    return result


def profile(k, calibration):
    estimates = {}
    for pair, stiffness in zip(service.PAIRS, k, strict=True):
        for sign in service.SIGNS:
            tag = service.key(pair, sign)
            x, extra = service.response(
                stiffness, *(calibration[label][tag] for label in service.CALIBRATION)
            )
            estimates[tag] = dict(deflection_mdeg=x, extrapolated=extra)
    return estimates


def margins(case, calibration):
    result = []
    for child in case["children"]:
        k = child["k_A2"]
        item = None
        if k is not None:
            values = profile(k, calibration)
            item = min(
                service.margin(x["deflection_mdeg"] * TORQUE / 1000) for x in values.values()
            )
            if not math.isfinite(item):
                raise ValueError("Invalid predicted margin")
        result.append(item)
    return result


def endpoints(rows, raw):
    """Check all learned decisions under three orderings before using any full spring score."""
    panels = {order: task.catalog(rows, order=order) for order in q.VIEWS}
    panel = panels["original"]
    base = q.decode(raw, len(panel.labels))
    scores, _, design = q.decide(rows, panels, base)
    full = {name: panel.project(v) for name, v in design.items()}
    out = {}
    for i, row in enumerate(rows):
        votes = {}
        for nam in METHODS[:2]:
            keys = [f"{nam}-{seed}" for seed in SEEDS]
            values = np.stack([q.a.logits(row, full[k][i]) for k in keys])
            decision = earlier.contest.vote(values)
            if decision["nominations"] != [scores["designers"][k][i] for k in keys]:
                raise ValueError("Changed nominated moves")
            votes[nam] = decision
        out[row["id"]] = votes
    return dict(labels=list(panel.labels), decisions=scores, votes=out)


def picks(plan, metadata, calibration):
    chosen = {}
    for j, name in enumerate(PARENTS):
        case = plan["cases"][name]
        r = case["row"]
        options = r["pairs"]
        chain = r["chains"]
        net = [chain[b][-1] - chain[a][-1] for a, b in options]
        above = margins(case, calibration)
        spring = max(
            range(len(options)), key=lambda i: above[i] if above[i] is not None else -math.inf
        )
        nominations = {k: metadata["votes"][name][k]["move"] for k in METHODS[:2]}
        nominations.update(
            prior=metadata["decisions"]["designers"]["prior"][j],
            estimate=net.index(max(net)),
            spring=spring,
        )
        tags = {}
        for method, move in nominations.items():
            game.exchange(r, move)
            tags[method] = case["children"][move]["carbon_sha256"]
        chosen[name] = dict(
            moves=nominations,
            drawings=tags,
            unique=sorted(set(nominations.values())),
            forecast_mdeg=above,
            net_ppm=net,
        )
    return chosen
