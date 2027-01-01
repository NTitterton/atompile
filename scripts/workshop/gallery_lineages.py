"""Turn verified Evolving Paths visits and service tests into an offline gallery."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from atompile import carbon_lineages as m
from atompile import lineage_replay as replay
from atompile.fetch import digest
from nanollm.workshop import evolving_paths as engine
from nanollm.workshop import lineage_archive as archive

if __package__:
    from . import gallery_bridges as previous
else:
    import gallery_bridges as previous

wheels = previous.wheels
e = m.e
OUTPUT = Path("site/lineages.js")
REPORT = Path("reports/gallery-lineages.json")
PREFIX = b"window.nanoLineages = "
LIMIT = 2_400_000
PINS = {
    str(wheels.OUTPUT): "7b1ab59648839b6b267f9e0d0de1df446e93beb5956496c6eb20aa20767c6327",
    str(wheels.REPORT): "db454404bb3c6c42df4478134cb20b16fc31cb976efc03dd426a707f04aeeb55",
    "scripts/workshop/gallery_pairs.py": "67a10e34cc7479060281d49fd0ee227138f3f5266760e619a948afc097927479",
    str(e.ROOTS): "9a150307c5d9850c7283d58e3854fb49a8280c5acc3f1456a060a298eb592af0",
    str(e.CONFIG): e.PIN,
}


def parent():
    wheels.checked(PINS)
    data = wheels.c.material(wheels.OUTPUT, wheels.PREFIX)
    wheels.checked(data["sources"])
    stock = e.stock()
    if (
        list(e.TAGS) != list(previous.SIGNS)
        or data["mass_mDa"] != e.MASS
        or data["torque"] != e.cut.TORQUE
        or sorted(stock.original) != data["old"]
        or data["cut"] + data["fill"] != [row[1] for row in stock.features["chains"]]
        or data["atoms"] != sum(stock.counts[:2])
        or stock.counts != m.COMPOSITION
    ):
        raise ValueError("Different stock wheel or fixture")
    return data, stock


def structures(data, stock, history):
    """Build each physical structure once, retaining its visits in every branch."""
    driver, body = engine.p.c.stock()
    arrays = wheels.unpack(data["stock"])
    if (
        wheels.verify_driver(wheels.Mesh(driver, body.base)) != data["driver_sha256"]
        or wheels.rim_groups(body) != data["rim"]
    ):
        raise ValueError("Changed reference driver or load sites")
    caps = {(x, y): p for x, y, p in data["caps"]}
    was = set(caps)
    checked = {}
    rim = {i for group in data["rim"] for i in group}

    def draw(sites, row):
        key = row["carbon_sha256"]
        if e.cut.edge.stamp(sites) != key or not rim.isdisjoint(sites):
            raise ValueError("Different placement or missing load sites")
        if key in checked:
            item = checked[key]
            if (
                item["margin"] != row["margin"]
                or item["k_A2"] != row["k_A2"]
                or item["drift"] != row["center_change_A"]
                or item["caps"] != row["caps"]
            ):
                raise ValueError("Conflicting visits")
            return
        variant = body.build(sites)
        if (
            variant.checks["center_change_angstrom"] != row["center_change_A"]
            or len(variant.caps) != row["caps"]
            or engine.p.composition(variant.part) != stock.counts
        ):
            raise ValueError("Unexpected termination or formula")
        z, x, edges = wheels.c.pose(wheels.Mesh(driver, variant.part))
        sha = wheels.fingerprint(z, x, edges)
        for edge, pos in zip(variant.caps.tolist(), x[len(variant.retained) :], strict=True):
            if caps.setdefault(tuple(edge), pos.tolist()) != pos.tolist():
                raise ValueError("Cap depends on other sites")
        wheels.reconstruct(arrays, caps, sites, sha)
        checked[key] = dict(
            sha=sha,
            drift=row["center_change_A"],
            caps=row["caps"],
            margin=row["margin"],
            k_A2=row["k_A2"],
            novel=len(stock.witness(sites)),
            bonds=len(edges),
        )

    branches = {}
    for root in e.STARTS:
        base = stock.roots[root]
        origin = base["carbon_sha256"]
        draw(base["removed"], base)
        starts = dict(paths=base["paths"], id=origin, arms={})
        branches[root] = starts
        for arm in e.ARMS:
            visits = []
            ids = {origin: frozenset(base["removed"])}
            slots = {origin: 0}
            for block in history[root][arm]:
                for turn, row in enumerate(block["children"]):
                    par, key = row["parent"], row["carbon_sha256"]
                    depth = block["round"]
                    if (
                        key in slots
                        or par not in slots
                        or depth != (visits[slots[par] - 1]["depth"] + 1 if slots[par] else 1)
                        or (row["estimate"] is None) != (arm == "shuffle")
                    ):
                        raise ValueError("Repeated wheel or unknown history")
                    sites = e.step(stock, ids[par], row["remove"], row["fill"])
                    if stock.witness(sites) != row["novel"]:
                        raise ValueError("Inconsistent carbon novelty")
                    draw(sorted(sites), row)
                    ids[key] = sites
                    visits.append(
                        dict(
                            id=key,
                            parent=slots[par],
                            depth=depth,
                            turn=turn,
                            cut=row["remove"],
                            fill=row["fill"],
                            rank=row["rank"],
                            expected=None if row["estimate"] is None else row["estimate"]["margin"],
                        )
                    )
                    slots[key] = len(visits)
            if not visits:
                raise ValueError("Missing search")
            starts["arms"][arm] = visits
    if len({v["sha"] for v in checked.values()}) != len(checked):
        raise ValueError("Repeated follower")
    return branches, checked, [[i, j, caps[i, j]] for i, j in sorted(set(caps) - was)]


def assemble(data, stock, history, doc, panel, choices, forces, original, sources):
    roots, shapes, extra = structures(data, stock, history)
    when = {}
    for root in e.STARTS:
        item = roots[root]
        key = item["id"]
        if original["drawings"][root]["carbon_sha256"] != key:
            raise ValueError("Different historical parent")
        when[key] = dict(
            name=root, tests=previous.cases(stock.roots[root], original["results"][root])
        )
        item["tickets"] = {}
        for name, gear in choices["tickets"][root].items():
            key = choices["jobs"][gear]["carbon_sha256"]
            endpoints = []
            for arm in e.ARMS:
                final = panel["groups"][root][arm]
                if name in e.ARMS and arm != name:
                    continue
                if key in final:
                    if name == arm and key != final[0]:
                        raise ValueError("Wrong arm winner")
                    slot = next(i for i, x in enumerate(item["arms"][arm], 1) if x["id"] == key)
                    endpoints.append([arm, slot])
            if not endpoints or name not in e.METHODS:
                raise ValueError("Winner outside finalist pool")
            item["tickets"][name] = endpoints
        if set(item["tickets"]) != set(e.METHODS):
            raise ValueError("Missing winner")
    if (
        doc["unique"] + 4 != len(shapes)
        or doc["trials"] != sum(len(r["arms"][a]) for r in roots.values() for a in e.ARMS)
        or set(choices["jobs"]) != set(forces["results"])
        or forces["jobs"] != choices["jobs"]
    ):
        raise ValueError("Wrong study totals")
    for gear, job in choices["jobs"].items():
        k = job["carbon_sha256"]
        if (
            k in when
            or job["k_A2"] != shapes[k]["k_A2"]
            or forces["drawings"][gear]["carbon_sha256"] != k
        ):
            raise ValueError("Different service drawing")
        when[k] = dict(name=gear, tests=previous.cases(job, forces["results"][gear]))
    f = stock.features
    return dict(
        version=1,
        sources=sources,
        roots=roots,
        shapes=shapes,
        extra=extra,
        measured=when,
        torque=e.cut.TORQUE,
        mass_mDa=e.MASS,
        driver=data["driver_sha256"],
        signs=list(e.TAGS),
        visits=doc["trials"],
        scale=e.cut.SCALE,
        reference=[f["angles_mdeg"][k] for k in e.TAGS],
        k_A2=f["k_A2"],
    )


def build(pin):
    if digest(e.RESULT) != pin:
        raise ValueError("Different service receipt")
    data, stock = parent()
    d, h, _ = archive.plans()
    if h["forces"] != pin or h["roots"] != PINS[str(e.ROOTS)]:
        raise ValueError("Different experiment")
    search, _ = e.locked(h["search"])
    panel, choices = m.v.locked(h["questions"], h["choices"])
    forces = d["forces"]
    history = e.read(e.RAW, search["archive"], e.LIMIT, True)
    if e.encode(replay.grade(d, forces["results"])) != e.encode(forces["decision"]):
        raise ValueError("Different final grades")
    sources = {
        **PINS,
        **{str(archive.sources()[name + ".json"]): h[k] for k, name in m.PLANS.items()},
        str(e.RAW): search["archive"],
        str(e.RESULT.with_suffix(".json.gz")): forces["raw"],
    }
    wheels.checked(sources)
    board = assemble(data, stock, history, search, panel, choices, forces, d["four"], sources)
    raw = PREFIX + wheels.c.encode(board).strip() + b";\n"
    if len(raw) > LIMIT or b"<" in raw:
        raise ValueError("Unexpected gallery size or content")
    note = dict(
        version=1,
        program=digest(Path(__file__)),
        sources=sources,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        driver=board["driver"],
        roots=len(board["roots"]),
        visits=board["visits"],
        distinct=search["unique"],
        tested=len(choices["jobs"]),
        tests=len(choices["jobs"]) * 8,
        tickets=len(e.STARTS) * len(e.METHODS),
        passed=forces["decision"]["all_eight"],
        extra_caps=len(board["extra"]),
    )
    return raw, wheels.c.encode(note)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    raw, receipt = build(args.result)
    wheels.c.prior.movie.once(OUTPUT, raw, args.verify)
    wheels.c.prior.movie.once(REPORT, receipt, args.verify)
    print(digest(OUTPUT), digest(REPORT), len(raw))


if __name__ == "__main__":
    main()
