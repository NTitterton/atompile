"""Rebuild and measure every admissible simultaneous interior removal."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile import four_cuts as rule
from atompile.fetch import digest

from . import load_paths as spring
from . import trim_candidates as shapes
from . import trim_exchange as transfer

f = shapes.f
p = transfer.cp.p
read = transfer.read
CFG = Path("configs/four-cuts.json")
OLD = Path("reports/trim-exchange.json")
PLAN = Path("reports/four-cuts-list.json")
VOTES = Path("reports/four-cuts-choices.json")


def metadata():
    config = read(CFG)
    if digest(CFG) != rule.PIN or any(
        Path(k).is_symlink() or digest(Path(k)) != v for k, v in config["sources"].items()
    ):
        raise ValueError("Different parent, settings or reference code")
    rule.validate(config)
    return dict(
        version="four-cuts-list-1",
        protocol=rule.PIN,
        sources={
            k.__name__: digest(Path(k.__file__))
            for k in (
                rule,
                rule.edge,
                rule.policies,
                rule.policies.game.prompt,
                p,
                p.c,
                f,
                spring,
                transfer,
            )
        },
    )


def stiffness(part):
    try:
        work, _ = spring.Network.build(part).solve()
    except ValueError as error:
        if str(error) not in ("Unrestrained mode", "Invalid spring solution"):
            raise
        return None
    if not np.isfinite(work).all() or np.min(work) <= 0:
        raise ValueError("Invalid elastic response")
    values = [round(float(v), 8) for v in 1 / work]
    rule.edge.units({"k_A2": values})
    return values


@lru_cache(maxsize=1)
def start():
    data = read(OLD)
    parent = data["drawings"][rule.START]
    base = data["results"][rule.START]
    angles = {k: v["along_mdeg"] for k, v in base["directions"].items()}
    driver, body = p.c.stock()
    cut = body.build(parent["removed"])
    desc = f.describe(f.Rig(rule.START, f.parts.Mesh(driver, cut.part)))
    if (
        parent["mass_mDa"] != rule.MASS
        or base["nominal_pN_nm"] != rule.TORQUE
        or not base["passed"]
        or base["returned"] != 8
        or rule.edge.stamp(parent["removed"]) != parent["carbon_sha256"]
        or any(parent[k] != v for k, v in desc.items())
    ):
        raise ValueError("Changed parent or reference deflections")
    paths = p.removable(parent["removed"])
    if len(paths) != rule.COUNT:
        raise ValueError("Changed removal inventory")
    stats, du = p.extension(cut)
    net = p.links()
    occupied = net.availability(parent["removed"]) == 0
    chains = []
    estimates = []
    # This is precisely the removal half of patches.estimate. It also
    # covers paths that have no partner of equal length on the gear.
    for path in paths:
        relevant, _ = net.terms(path)
        ppm = float(np.sum(du[relevant[occupied[relevant]]] ** 2)) * (1e6 / stats["score_A2"])
        if not np.isfinite(ppm) or ppm < 0:
            raise ValueError("Invalid loss")
        estimates.append(ppm)
        chains.append([-1, list(path), *transfer.cp.q.locations(path), round(ppm)])
    paired = p.estimate(parent["removed"], p.choices(parent["removed"]))
    if paired.score != stats["score_A2"] or any(
        estimates[paths.index(k)] != v * (1e6 / paired.score) for k, v in paired.loss.items()
    ):
        raise ValueError("Removal estimate disagrees with the exchange rule")
    labels = rule.panel(chains).labels
    features = dict(
        chains=chains,
        loss_ppm=estimates,
        labels=list(labels),
        conflicts=rule.conflicts(paths, p.graph()),
        checked_against_exchange=len(paired.loss),
        composition=list(p.composition(cut.part)),
        k_A2=stiffness(cut.part),
        angles_mdeg=angles,
        carbon_sha256=parent["carbon_sha256"],
    )
    if features["k_A2"] is None:
        raise ValueError("Missing initial spring constants")
    return parent, features


def options(features):
    paths = [tuple(ch[1]) for ch in features["chains"]]
    return {k: rule.choices(paths, features["conflicts"], k) for k in rule.GROUPS}


def reconstruct(group, indices):
    parent, features = start()
    count, size, _, _, mass = rule.GROUPS[group]
    driver, body = p.c.stock()
    ids = rule.sites(parent, features["chains"], indices)
    cut = body.build(ids)
    composition = p.composition(cut.part)
    if (
        len(indices) != count
        or len(ids) - len(parent["removed"]) != size
        or tuple(x - y for x, y in zip(features["composition"], composition, strict=True))
        != (size, 2 * count, 2 * size - count)
        or p.c.mass(driver.atoms) + p.c.mass(cut.part.atoms) != mass
    ):
        raise ValueError("Wrong formula, bond count or mass")
    return cut, ids


def test_set(group, indices):
    try:
        cut, ids = reconstruct(group, indices)
    except p.c.Rejected as error:
        if not str(error) or str(error) == "eligible":
            raise
        return dict(paths=list(indices), status=str(error))
    _, stats = start()
    after = stiffness(cut.part)
    if after is not None and any(
        a > b + 1
        for a, b in zip(rule.edge.units({"k_A2": after}), rule.edge.units(stats), strict=True)
    ):
        raise ValueError("Removing springs increased stiffness")
    return dict(
        paths=list(indices),
        status="eligible",
        carbon_sha256=rule.edge.stamp(ids),
        k_A2=after,
        margin=rule.minimum_margin(stats["angles_mdeg"], stats["k_A2"], after),
        caps=len(cut.caps),
        center_change_A=cut.checks["center_change_angstrom"],
    )


def build(reverse):
    info = metadata()
    _, features = start()
    panels = options(features)
    rows = {}
    order = -1 if reverse else 1
    for group in list(panels)[::order]:
        rows[group] = []
        for j, entry in enumerate(panels[group][::order], 1):
            rows[group].append(test_set(group, entry))
            if not j % 30 or j == len(panels[group]):
                print(
                    "reverse" if reverse else "forward",
                    group,
                    j,
                    "of",
                    len(panels[group]),
                    flush=True,
                )
        rows[group] = rows[group][::order]
    report = dict(**info, features=features, drawings=rows, summary=rule.summary(rows))
    inspect(report)
    return report


def inspect(report):
    parent, features = start()
    rows = report["drawings"]
    head = metadata()
    if (
        set(report) != set(head) | {"features", "drawings", "summary"}
        or any(report[k] != v for k, v in head.items())
        or features != report["features"]
        or set(rows) != set(rule.GROUPS)
        or rule.summary(rows) != report["summary"]
    ):
        raise ValueError("Different parent or shape tests")
    seen = Counter()
    for group, panel in options(features).items():
        for entry, indices in zip(rows[group], panel, strict=True):
            if list(indices) != entry["paths"]:
                raise ValueError("Different carbon proposals")
            if entry["status"] != "eligible":
                if not entry["status"] or set(entry) != {"status", "paths"}:
                    raise ValueError("Missing rejection status")
                continue
            uid = rule.edge.stamp(rule.sites(parent, features["chains"], indices))
            if uid != entry["carbon_sha256"] or entry["margin"] != rule.minimum_margin(
                features["angles_mdeg"], features["k_A2"], entry["k_A2"]
            ):
                raise ValueError("Different drawing or prediction")
            seen[uid] += 1
    if any(n != 1 for n in seen.values()):
        raise ValueError("Repeated body")


def frozen(pin):
    if PLAN.is_symlink() or digest(PLAN) != pin:
        raise ValueError("Unverified candidate list")
    report = read(PLAN)
    inspect(report)
    return report
