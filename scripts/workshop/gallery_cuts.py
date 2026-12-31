"""Recover the 453 legal sets of carbon paths and all 207 balanced follower drawings."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import cut_load_test as scoring
from atompile.fetch import digest
from nanollm.workshop import four_cuts as study

if __package__:
    from . import gallery_repairs as prior
else:
    import gallery_repairs as prior

atlas = prior.atlas
rule = study.rule
cuts = study.p.c
encode = prior.encode
PREFIX = b"window.nanoCuts = "
OUTPUT = Path("site/chains.js")
PROOF = Path("reports/gallery-cuts.json")
RESULT = Path("reports/four-cuts.json")
NOTICE = Path("third_party/Diamond_Machine_Parts.LICENSE")
PINS = {
    str(NOTICE): "43ff979cc21be8d41bd92072ef0e5b81b44432f9cd932869659436d6e643c5af",
    "site/machines.js": "e805cf6ad7248f163bd9dc0cd192cc6830bd68eef3b78bc09af53e8fdb8d51e6",
    "site/repairs.js": "805d5f6dd7e6c9dfe0eef0e86ee321ee6b7ab92e0a756c6ab061beceb8a33c70",
    "reports/trim-exchange.json": "e38387a55dc30857dc37c1edd7a01cd469f2289c80e181134f2c0b1f9e1a9f91",
    "scripts/workshop/gallery_repairs.py": "85ef191b653fc31765703aceaa508b7770102681da915f72b3b092bba28f67a5",
    "scripts/workshop/gallery.py": "6bd15e6ece715a2da44ef0d22b7edc8be53a882edf8c4857178a282923b7abd5",
    "src/nanollm/workshop/four_cuts.py": "86fd13f9845b3de18e6d4684c094e3fc8aad384140fde7dd0153f6f377355d9f",
    "src/atompile/cut_load_test.py": "1a5ede1b9fdde68f6c3562a87a37b283ff2d927eee29707b5d357e6a2cd21629",
    "reports/four-cuts-list.json": "868fd94e286ace94004283196531c07b7baaca5e5d4b70a340da84c4cda3595f",
    "reports/four-cuts-choices.json": "5c45346b65e3a1922705857edaac30f1853a40e99244ef3811fbccaabf07da07",
}


def material(path, prefix):
    doc = path.read_bytes()
    if not doc.startswith(prefix) or not doc.endswith(b";\n"):
        raise ValueError("Unexpected gallery asset")
    return json.loads(doc[len(prefix) : -2])


def fingerprint(z, xyz, bonds):
    h = hashlib.sha256()
    for x, t in ((z, "u1"), (xyz, "<f8"), (bonds, "<u2")):
        bits = np.ascontiguousarray(x, dtype=t)
        if not np.array_equal(bits, x):
            raise ValueError("Lossy geometry conversion")
        h.update(bits.tobytes())
    return h.hexdigest()


def pose(mesh):
    _, right = mesh.place(mesh.poses(0, 5, 81.5, -5.75))
    return right.numbers, right.xyz, mesh.follower.bonds


def reference(driver, variant):
    original = material(atlas.OUT, atlas.PREFIX.encode())
    extra = material(prior.OUTPUT, prior.PREFIX)
    part = extra["designs"][rule.START]["follower"]

    def array(raw, fmt):
        return np.frombuffer(base64.b64decode(raw, validate=True), fmt)

    def both(key, dt):
        return np.concatenate([array(entry[key], dt) for entry in (original, extra)])

    indexes = array(part["indices"], "<u2")
    numbers = both("z", "u1")[indexes]
    coords = both("xyz", "<f8").reshape(-1, 3)[indexes]
    edges = array(part["bonds"], "<u2").reshape(-1, 2)
    ref = fingerprint(numbers, coords, edges)
    fresh = pose(study.f.parts.Mesh(driver, variant.part))
    if ref != fingerprint(*fresh) or part["mass_mDa"] + original["driver"]["mass_mDa"] != rule.MASS:
        raise ValueError("Changed Move 42 in the gallery")
    return fresh, ref


def balance(body, ids):
    """Recover the screening value even for candidates rejected before the cap checks."""
    removed = np.zeros(len(body.z), bool)
    removed[ids] = True
    removed[body.child] = removed[body.parent]
    mask = ~removed[body.u] & removed[body.v]
    a, b = body.u[mask], body.v[mask]
    order = np.lexsort((b, a))
    a, b = a[order], b[order]
    rays = body.xyz[b] - body.xyz[a]
    sites = body.xyz[a] + cuts.carve.LENGTH * rays / np.linalg.norm(rays, axis=1)[:, None]
    atoms = cuts.Atoms(
        np.r_[body.z[~removed], np.ones(len(a), body.z.dtype)],
        np.vstack((body.xyz[~removed], sites)),
    )
    _, center = cuts.carve.centered(atoms)
    return float(np.linalg.norm((center - body.center)[:2]))


def labels(trial):
    """Each new hydrogen is identified by both ends of its cut bond."""
    tags = [*map(int, trial.retained), *map(tuple, trial.caps.tolist())]
    if len(set(tags)) != len(tags) or len(tags) != len(trial.part.atoms.numbers):
        raise ValueError("Ambiguous surface reconstruction")
    return tags


def restore(before, change):
    z, xyz, bonds = before
    count = len(z) - len(change["drop"]) + len(change["add"])
    keep = np.ones(len(z), bool)
    keep[change["drop"]] = False
    old = np.ones(count, bool)
    added = np.asarray(change["add"], int).reshape(-1, 2)
    old[added[:, 0]] = False
    if old.sum() != keep.sum() or count != change["sites"]:
        raise ValueError("Invalid insertions")
    numbers = np.ones(count, dtype=z.dtype)
    points = np.empty((count, 3))
    numbers[old] = z[keep]
    points[old] = xyz[keep]
    points[~old] = np.frombuffer(base64.b64decode(change["xyz"], validate=True), "<f8").reshape(
        -1, 3
    )
    remap = np.full(len(z), -1)
    remap[keep] = np.flatnonzero(old)
    retained = remap[bonds]
    retained = retained[(retained >= 0).all(1)]
    edges = np.empty((len(retained) + len(added), 2), int)
    prior_edge = np.ones(len(edges), bool)
    prior_edge[added[:, 0] + len(edges) - count] = False
    edges[prior_edge] = retained
    edges[~prior_edge] = added[:, ::-1]
    if fingerprint(numbers, points, edges) != change["digest"]:
        raise ValueError("Reconstruction changed the atoms or bonds")
    return numbers, points, edges


def delta(driver, old, origin, variant):
    z, x, bonds = pose(study.f.parts.Mesh(driver, variant.part))
    after = labels(variant)
    wanted = set(after)
    drop = [j for j, key in enumerate(old) if key not in wanted]
    kept = [key for key in old if key in wanted]
    have = set(old)
    if kept != [key for key in after if key in have]:
        raise ValueError("Surviving sites changed order")
    additions = []
    sites = []
    for i, key in enumerate(after):
        if key in have:
            continue
        u, v = bonds[i + len(bonds) - len(z)]
        if z[i] != 1 or i != v or not isinstance(key, tuple):
            raise ValueError("Expected one newly bonded hydrogen")
        additions.append([i, int(u)])
        sites.append(x[i])
    patch = dict(
        drop=drop,
        add=additions,
        xyz=atlas.pack(sites, "<f8"),
        sites=len(z),
        digest=fingerprint(z, x, bonds),
    )
    restore(origin, patch)
    return patch


def cases(driver, body, origin, old, panel):
    parent, features = study.start()
    results = []
    for group, bank in panel["drawings"].items():
        for rec in bank:
            paths = rec["paths"]
            ids = rule.sites(parent, features["chains"], paths)
            drift = balance(body, ids)
            common = dict(paths=paths, shift=drift, group=group, mass=rule.GROUPS[group][-1])
            if rec["status"] != "eligible":
                if rec["status"] != "imbalance" or drift <= cuts.MAX_DRIFT:
                    raise ValueError("Unexpected rejection reason")
                results.append(common)
                continue
            if drift != rec["center_change_A"] or drift > cuts.MAX_DRIFT:
                raise ValueError("Different balance test")
            variant, official = study.reconstruct(group, paths)
            if ids != official or len(variant.caps) != rec["caps"]:
                raise ValueError("Changed reduction")
            patch = delta(driver, old, origin, variant)
            estimates = scoring.estimates(features, rec)
            angles = {k: q["deflection_mdeg"] * rule.TORQUE / 1000 for k, q in estimates.items()}
            if round(rule.SCALE * min(map(rule.service.margin, angles.values()))) != rec["margin"]:
                raise ValueError("Changed spring estimates")
            results.append(dict(**common, change=patch, forecast=angles, key=rec["carbon_sha256"]))
    if (
        len(results) != 453
        or len({tuple(r["paths"]) for r in results}) != 453
        or sum("change" in r for r in results) != 207
    ):
        raise ValueError("Missing candidates")
    return results


def base():
    for k, pin in PINS.items():
        if Path(k).is_symlink() or digest(Path(k)) != pin:
            raise ValueError("Different gallery or source study")
    parent, features = study.start()
    panel = study.frozen(PINS[str(study.PLAN)])
    choices = study.read(study.VOTES)
    if choices["plan"] != PINS[str(study.PLAN)] or choices["traversals"] != 2:
        raise ValueError("Different original nominations")
    driver, body = cuts.stock()
    variant = body.build(parent["removed"])
    origin, ref = reference(driver, variant)
    old = labels(variant)
    chains = []
    for chain in features["chains"]:
        sites = chain[1]
        obs = [old.index(i) for i in sites]
        if not all(origin[0][j] == 6 for j in obs):
            raise ValueError("Chain contains a hydrogen")
        center = origin[1][obs].mean(axis=0)
        chains.append(dict(original=sites, local=obs, center=center.tolist()))
    rows = cases(driver, body, origin, old, panel)
    original = study.read(study.OLD)["results"][rule.START]
    return dict(
        version=1,
        parent=rule.START,
        geometry=ref,
        cad_notice=NOTICE.read_text("utf-8"),
        base_mass=rule.MASS,
        base_drift=parent["center_change_A"],
        original=atlas.table(original),
        chains=chains,
        conflicts=features["conflicts"],
        candidates=rows,
        players=choices["jobs"],
        drift_limit=cuts.MAX_DRIFT,
        band=list(rule.service.arc.BAND),
    )


def measured(data, report):
    jobs = report["jobs"]
    if (
        report["nominal_pN_nm"] != rule.TORQUE
        or report["states"] != report["repeated"]
        or jobs != data["players"]
        or len(jobs) != 11
        or report["decision"] != scoring.grade(jobs, report["drawings"], report["results"])
    ):
        raise ValueError("Nominations and static results disagree")
    by_paths = {tuple(x["paths"]): x for x in data["candidates"]}
    cases = {}
    for name, task in jobs.items():
        row = by_paths[tuple(task["paths"])]
        trial = report["drawings"][name]
        result = report["results"][name]
        if (
            trial["carbon_sha256"] != row["key"]
            or trial["paths"] != row["paths"]
            or trial["follower_atoms"] != row["change"]["sites"]
            or trial["group"] != row["group"]
            or trial["center_change_A"] != row["shift"]
            or result["mass_mDa"] != row["mass"]
            or result["fallback"]
        ):
            raise ValueError("Changed drawing or spring fallback")
        cases[name] = atlas.table(result)
    return cases


def build(pin):
    data = base()
    if RESULT.is_symlink() or digest(RESULT) != pin:
        raise ValueError("Use the verified four-cut report")
    checks = measured(data, study.read(RESULT))
    pins = {**PINS, str(RESULT): pin}
    out = dict(**data, tests=checks, sources=pins)
    raw = PREFIX + encode(out).strip() + b";\n"
    if b"<" in raw or len(raw) > 2_500_000:
        raise ValueError("Invalid page data")
    proof = dict(
        version=1,
        sources=pins,
        program=digest(Path(__file__)),
        drawing=data["geometry"],
        sets=len(data["candidates"]),
        balanced=sum("change" in row for row in data["candidates"]),
        measured=len(checks),
        tests=sum(len(v["cases"]) for v in checks.values()),
        bytes=len(raw),
        sha256=prior.movie.sha(raw),
    )
    return raw, encode(proof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data, note = build(args.result)
    prior.movie.once(OUTPUT, data, args.verify)
    prior.movie.once(PROOF, note, args.verify)
    print(digest(OUTPUT), digest(PROOF), len(data))


if __name__ == "__main__":
    main()
