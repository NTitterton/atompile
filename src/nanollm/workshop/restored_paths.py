"""Rebuild restored paths and compute elastic estimates before any force tests."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from atompile import restored_paths as rule

from . import four_cuts as original

p = original.p
cut = rule.cut


def openings(old, cutout, gaps):
    """Hold every existing site fixed and relax only the newly filled carbon chain."""
    net = p.links()
    stats, du = p.extension(cutout)
    missing = net.availability(old)
    paired = p.estimate(old, p.choices(old))
    if stats["score_A2"] != paired.score:
        raise ValueError("Changed parent displacement")
    added = []
    tags = []
    for gap in gaps:
        ix, count = net.terms(gap)
        active = ix[missing[ix] == count]
        cols = (3 * np.array(gap)[:, None] + np.arange(3)).ravel()
        matrix = net.matrix[active][:, cols].toarray()
        initial = du[active]
        change = np.linalg.lstsq(matrix, -initial, rcond=None)[0]
        energy = float(np.sum((initial + matrix @ change) ** 2))
        if (
            not np.isfinite(energy)
            or energy < 0
            or (gap in paired.gain and energy != paired.gain[gap])
        ):
            raise ValueError("Unexpected endpoint gain")
        ppm = energy * (1e6 / stats["score_A2"])
        added.append(ppm)
        tags.append([1, list(gap), *original.transfer.cp.q.locations(gap), round(ppm)])
    return tags, added, len(paired.gain)


@lru_cache(maxsize=1)
def inputs():
    rule.config()
    original.metadata()
    parent, data = original.start()
    if data != original.read(original.PLAN)["features"]:
        raise ValueError("Changed removal data")
    old = parent["removed"]
    driver, body = p.c.stock()
    part = body.build(old)
    gaps = p.openings(old)
    if len(gaps) != rule.RESTORES:
        raise ValueError("Changed opening inventory")
    tags, added, n = openings(old, part, gaps)
    adj = p.graph()
    touching = [
        [i, j]
        for i, r in enumerate(data["chains"])
        for j, gap in enumerate(gaps)
        if any(not set(adj[k]).isdisjoint(gap) for k in r[1])
    ]
    features = dict(
        chains=data["chains"] + tags,
        ppm=data["loss_ppm"] + added,
        conflicts=data["conflicts"],
        touches=touching,
        paired_gains=n,
        composition=data["composition"],
        angles_mdeg=data["angles_mdeg"],
        k_A2=data["k_A2"],
        carbon_sha256=data["carbon_sha256"],
    )
    features["labels"] = list(rule.panel(features).labels)
    return features, old, driver, body


def reconstruct(action):
    features, old, driver, body = inputs()
    ids = rule.sites(old, features, action)
    new = body.build(ids)
    loss = tuple(
        x - y for x, y in zip(features["composition"], p.composition(new.part), strict=True)
    )
    if (
        loss != rule.LOSS
        or p.c.mass(driver.atoms) + p.c.mass(new.part.atoms) != rule.MASS
        or cut.edge.stamp(ids) != p.c.stamp(ids)
    ):
        raise ValueError("Changed bond count, mass or formula")
    return new, ids


def measure(action):
    try:
        new, ids = reconstruct(action)
    except p.c.Rejected as error:
        if str(error) not in rule.REJECTED:
            raise
        return dict(paths=list(action), status=str(error))
    features = inputs()[0]
    k = original.stiffness(new.part)
    return dict(
        paths=list(action),
        status="eligible",
        carbon_sha256=cut.edge.stamp(ids),
        caps=len(new.caps),
        drift_A=new.checks["center_change_angstrom"],
        k_A2=k,
        margin=cut.minimum_margin(features["angles_mdeg"], features["k_A2"], k),
    )


def check(action):
    record = measure(action)
    features, old, _, _ = inputs()
    rule.inspect(record, action, features)
    if record["status"] == "eligible":
        ids = rule.sites(old, features, action)
        taken, restored = rule.paths(features, action)
        if (
            set(old) - set(ids) != set(restored)
            or set(ids) - set(old) != set(taken)
            or sorted((set(ids) - set(taken)) | set(restored)) != old
        ):
            raise ValueError("Irreversible edit")
    return record
