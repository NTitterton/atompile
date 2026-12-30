"""Bind the original six free-rim parents to new player submissions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from atompile import flexible_exchange as api
from atompile.fetch import digest

from . import chain_pairs as g
from . import flex_panel as panel

SPEC = Path("configs/flexible-exchange.json")
PIN = "8a88c873a9838de10a1e81bfe7f22e22de8ab183e332c65dba52137365d2cba8"
SELECT = Path("reports/flexible-exchange-parents.json")
PLAN = Path("reports/flexible-exchange-plan.json")
REPORT = Path("reports/flexible-exchange.json")
RAW = Path("reports/flexible-exchange.json.gz")
ROOT = Path("runs/flexible-exchange")
FLEX = Path("reports/sector-flex.json")
RETURNS = Path("reports/rim-recovery.json")


def read(path, pin):
    if not pin or path.is_symlink() or not path.is_file() or digest(path) != pin:
        raise ValueError("Unexpected study record")
    return json.loads(path.read_bytes())


def settings():
    spec = read(SPEC, PIN)
    for name, pin in spec["sources"].items():
        if Path(name).is_symlink() or digest(Path(name)) != pin:
            raise ValueError("Changed published controls")
    if (
        tuple(spec["methods"]) != api.METHODS
        or tuple(spec["seeds"]) != api.t.SEEDS
        or spec["view"] != "original"
        or spec["target_ppm"] != api.flex.TARGET
        or tuple(spec["loads"]) != api.flex.LOADS[1:]
        or spec["max_A"] != api.returns.THRESHOLDS[1]
        or spec["max_eV"] != api.returns.ENERGY
    ):
        raise ValueError("Changed comparison or flex criterion")
    return spec


def source():
    modules = (
        api,
        api.a,
        api.game,
        api.choices,
        api.t,
        api.flex,
        api.returns,
        panel,
        g,
        g.c,
        g.p,
        g.q,
    )
    return {
        **{v.__name__: digest(Path(v.__file__)) for v in modules},
        __name__: digest(Path(__file__)),
    }


def baseline():
    pins = settings()["sources"]
    return (
        read(panel.PLAN, pins[str(panel.PLAN)]),
        read(FLEX, pins[str(FLEX)])["responses"],
        read(RETURNS, pins[str(RETURNS)])["outcomes"]["direct"]["drawings"],
    )


def array_id(data, dtype):
    return hashlib.sha256(np.ascontiguousarray(data, dtype=dtype).tobytes()).hexdigest()


def drawing(part):
    return dict(
        numbers=array_id(part.atoms.numbers, "<i8"),
        xyz=array_id(part.atoms.xyz, "<f8"),
        bonds=array_id(part.bonds, "<i8"),
    )


def fixture(part, arcs, reference):
    for j in arcs:
        if panel.common(panel.Fixture.build(part, j)) != reference[str(j)]:
            raise ValueError("Changed support or applied force")


def parents(cases):
    ref, responses, returns = baseline()
    index = {entry[1]["id"]: i for i, entry in enumerate(cases)}
    if len(index) != len(cases) or len(index) != 440 or len(ref["items"]) != 6:
        raise ValueError("Missing parent inventory")
    rows = []
    for q in ref["items"]:
        name = q["id"]
        i = index[name]
        menu, row = cases[i]
        api.game.check(row)
        parent = panel.rotor(menu, "parent")
        arcs = q["arcs"]
        fixture(parent, arcs, ref["fixture"])
        data = responses[name + ".parent"]
        if (
            row["parent"] != q["shapes"]["parent"]
            or row["parent"] != menu["carbon_sha256"]
            or q["pair_mDa"] != menu["pair_mDa"]
            or q["counts"] != menu["counts"]
            or set(data) != set(map(str, arcs))
            or not row["pairs"]
            or any(k["status"] != "resolved" for k in data.values())
            or set(g.moves(row)) & {g.q.edit(x) for x in menu["options"]}
        ):
            raise ValueError("Changed parent, replaced sector or reused prior edit")
        rows.append(
            dict(
                id=name,
                index=i,
                parent=row["parent"],
                arcs=arcs,
                counts=q["counts"],
                pair_mDa=q["pair_mDa"],
                moves=len(row["pairs"]),
                chains=len(row["chains"]),
                prior_return=returns[name + ".parent"][1],
                drawing=drawing(parent),
            )
        )
    return dict(
        version="flexible-exchange-parents-1",
        rules=PIN,
        source=source(),
        inventory=digest(g.PLAN),
        parents=rows,
        fixture=ref["fixture"],
    )


def selection():
    return parents(g.read(settings()["sources"][str(g.PLAN)])["test"])


def rebuild(menu, row, move, arcs, fields):
    driver, bank = g.c.stock()
    ids = np.asarray(menu["body_carbons"])
    m = g.p.Exchange(*api.game.exchange(row, move))
    changed = m.indices(ids)
    if (
        list(changed) != api.game.edit(row, move, menu["body_carbons"])
        or m.reversed() not in g.p.choices(changed)
        or not np.array_equal(m.reversed().indices(changed), ids)
    ):
        raise ValueError("Change cannot be reversed at identical atom indices")
    part = bank.build(changed).part
    if (
        list(g.p.composition(part)) != menu["counts"]
        or g.c.mass(part.atoms) + g.c.mass(driver.atoms) != menu["pair_mDa"]
        or g.c.stamp(changed)
        in {menu["carbon_sha256"], *(q["carbon_sha256"] for q in menu["options"])}
    ):
        raise ValueError("Changed mass, composition or old drawing")
    fixture(part, arcs, fields)
    detail = dict(
        move=move,
        remove=list(m.remove),
        fill=list(m.fill),
        carbon_sha256=g.c.stamp(changed),
        drawing=drawing(part),
    )
    return part, detail


def candidates(selected, cases, note, raw):
    if selected != parents(cases) or selected["inventory"] != note["inventory"]:
        raise ValueError("Changed free-rim selection")
    submissions = []
    for info in selected["parents"]:
        i = info["index"]
        menu, row = cases[i]
        picks = api.choose(row, i, note, raw)
        changes = {}
        for j in sorted(set(picks["moves"].values())):
            _, data = rebuild(menu, row, j, info["arcs"], selected["fixture"])
            changes[str(j)] = data
        submissions.append(dict(id=info["id"], **picks, changes=changes))
    return submissions


def nominate(selection_pin, choices):
    from . import exchange_players as models

    selected = read(SELECT, selection_pin)
    note, raw, cases, _ = models.locked(choices)
    data = candidates(selected, cases, note, raw)
    return dict(
        version="flexible-exchange-plan-1",
        rules=PIN,
        source=source(),
        selector=digest(Path(models.__file__)),
        selection=selection_pin,
        choices=choices,
        models=note["fit"],
        submitted=data,
        distinct=sum(len(row["changes"]) for row in data),
    )


def jobs(plan_pin):
    """Rebuild only the nominated drawings, preserving the original masses."""
    p = read(PLAN, plan_pin)
    selected = read(SELECT, p["selection"])
    if p != nominate(p["selection"], p["choices"]):
        raise ValueError("Changed nominations or score arrays")
    cases = g.read(selected["inventory"])["test"]
    out = []
    for i, (row, group) in enumerate(zip(selected["parents"], p["submitted"], strict=True)):
        menu, options = cases[row["index"]]
        for key in sorted(group["changes"], key=int):
            out.append(
                (
                    f"{i}-{int(key):04d}",
                    menu,
                    options,
                    group["changes"][key],
                    row["arcs"],
                    selected["fixture"],
                )
            )
    return out


def write(path, record, verify):
    body = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    if path.is_symlink() or not verify and path.exists():
        raise ValueError("Use fresh output")
    if not verify:
        g.atomic(path, body)
    if path.read_bytes() != body:
        raise ValueError("Different output")
    print(path, digest(path), flush=True)
