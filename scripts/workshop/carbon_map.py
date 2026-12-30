"""Show the exact carbon sites traded on a fixed-mass gear and the measured return."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from atompile import rim_patch as patch
from atompile.fetch import digest
from nanollm.workshop import return_exchange as swaps

PINS = {
    "reports/return-exchange-plan.json": "f3770c122ee46577eea482a6333af4b3786252d86aa3d284d29e7c8376bd5037",
    "reports/return-exchange-screen.json": "acacc40df3ff1d131825ddd560574591c4c0244e4733e8faa1ae6b14ab30667f",
    "reports/rim-patch-plan.json": "5dc77d266f507f9f7e4fb4df4be60148bece6ac74c5e2b051be6a456b0dc6d41",
    "reports/rim-patch.json": "ef6f1e4ed99c03bb8c3f30baf4e70c59e0f46fca7fb86ecdebbf06c5b44864e9",
    "reports/steady-patch.json": "3fdd2a0c97a4d0ef8e710f70bd8bae90b348da497a75800f1466070c4844460e",
    "reports/service-loads.json": "3dbf5a7fbbdee93cea0ba767eb64ab6ae5b222ab664fd4c574808a44400f9272",
}
PAGE = Path("examples/assembly/carbon-map.html")
TICKS = 500
TEXT = Path(__file__).with_suffix(".html")


def pack(x):
    small = np.asarray(x, dtype="<i2")
    if not np.array_equal(x, small):
        raise ValueError("Unexpected atom identifier or coordinate")
    return base64.b64encode(small.tobytes()).decode("ascii")


def source(key):
    p = Path("reports") / (key + ".json")
    if p.is_symlink() or digest(p) != PINS[str(p)]:
        raise ValueError("Changed repair record")
    return json.loads(p.read_bytes())


def geometry(plan, locations):
    cp = swaps.cp
    _, base = cp.c.stock()
    carbon = base.z == 6
    sites = np.flatnonzero(carbon)
    xyz = base.xyz[sites]
    coords = np.column_stack([sites, np.rint(TICKS * xyz)])
    pairs = np.column_stack((base.u, base.v))
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    parent = base.build(plan["deleted"])
    ids = np.asarray(locations["core"])
    core = parent.retained[ids[parent.part.atoms.numbers[ids] == 6]]
    if len(core) != 10 or len(ids) != 29 or not carbon[core].all():
        raise ValueError("Different carbon patch")
    for i in range(88):
        sha, changed = swaps.rotor(plan["row"], i, plan["deleted"])
        deleted = swaps.task.game.edit(plan["row"], i, plan["deleted"])
        live = carbon.copy()
        live[deleted] = False
        links = pairs[np.all(live[pairs], axis=1)]
        child_core = locations["links"][sha]["core"]
        if (
            sha != plan["children"][i]["carbon_sha256"]
            or list(cp.p.composition(changed)) != plan["counts"]
            or not np.array_equal(base.xyz[live], changed.atoms.xyz[changed.atoms.numbers == 6])
            or not np.array_equal(parent.part.atoms.xyz[ids], changed.atoms.xyz[child_core])
            or len(links) != plan["counts"][2]
        ):
            raise ValueError("Incorrect geometry, topology, mass or patch positions")
    return dict(
        ticks=TICKS,
        xyz=pack(coords),
        edges=pack(pairs),
        absent=plan["deleted"],
        patch=core.tolist(),
    )


def panel():
    book = swaps.frozen(PINS[str(swaps.PLAN)])
    screen = source("return-exchange-screen")
    before = source("service-loads")["bodies"][swaps.task.PARENT]["levels"]["high"]["directions"][
        "04-"
    ]
    local = source("rim-patch")
    markers = source("rim-patch-plan")
    later = source("steady-patch")
    names = {**screen["nominations"], **screen["extra"]}
    rows = []
    for j, item in enumerate(local["rows"]):
        order = screen["readings"][j]
        remove, fill = swaps.task.game.exchange(book["row"], j)
        if (
            item["gear"] != book["children"][j]["carbon_sha256"]
            or item["passed"] != order["passed"]
            or item["move"] != j
        ):
            raise ValueError("Inconsistent drawing or verdict")
        states = [patch.label(item["states"][k], 0.25) for k in ("zero", "04-", "04-.off")]
        case = later["bodies"].get(str(j))
        complete = None
        if case:
            if (
                case["carbon_sha256"] != item["gear"]
                or case["levels"]["high"]["directions"]["04-"] != order
            ):
                raise ValueError("Changed screening pulse")
            complete = dict(
                passed=case["assessment"]["passed"],
                margin=case["assessment"]["min_resolved_margin_mdeg"],
            )
        rows.append(
            dict(
                id=j,
                gear=item["gear"],
                cut=list(remove),
                fill=list(fill),
                states=states,
                passed=order["passed"],
                valid=order["valid"],
                twist=item["twist_mdeg"],
                shift=item["maximum_A"],
                selected=[k for k, v in names.items() if v == j],
                service=complete,
            )
        )
    if (
        len(rows) != 88
        or sum(x["passed"] for x in rows) != 49
        or sum(not x["valid"] for x in rows) != 18
        or [x["id"] for x in rows if x["service"]] != [16, 19, 20, 87]
    ):
        raise ValueError("Incomplete repair comparison")
    return dict(
        geometry=geometry(book, markers),
        rows=rows,
        original=before["back"]["max_A"],
        scale=markers["scale_A"],
        mass=book["mass_mDa"],
        counts=book["counts"],
        sources=PINS,
    )


def page(data):
    template = TEXT.read_text()
    if template.count("{{DATA}}") != 1:
        raise ValueError("Unexpected template")
    serial = swaps.canonical(data).decode("ascii").replace("<", "\\u003c")
    return template.replace("{{DATA}}", serial)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=PAGE)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if not args.verify and args.out.exists():
        cli.error("Fresh target required")
    data = panel()
    swaps.storage.write_once(args.out, page(data).encode(), args.verify)
    print(digest(args.out), len(data["rows"]), data["geometry"]["patch"])


if __name__ == "__main__":
    main()
