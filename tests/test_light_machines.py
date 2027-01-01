import json
import math
from copy import deepcopy
from pathlib import Path

import pytest
from test_light_drive import load

from atompile import light_machines as m


def test_inventory():
    assert list(m.STATIC) == list(m.rule.PANELS)
    assert len(m.PLANS) == 22
    assert m.STATIC == {"cuts": 83, "restored": 12, "paired": 16, "bridges": 5, "evolved": 10}
    assert m.SIZES["candidates"] == dict(geometry=126)
    assert m.SIZES["loads"] == dict(static=1008)
    assert m.SIZES["matched"] == dict(confirmation=224)
    assert m.SIZES["trials"] == dict(confirmation=448)
    assert m.SIZES["intervals"] == dict(confirmation=1344)
    with pytest.raises(ValueError):
        m.require({}, {})


def group():
    loads = [
        load(angle=19),
        load(returns=False),
        load(valid=False, returns=False),
        load(angle=41),
        load(),
    ]
    results = {f"pick-{i}": v for i, v in enumerate(loads)}
    for row in results.values():
        for item in row["directions"].values():
            item["actual_pN_nm"] = item["load"] if item["valid"] else None
    order = m.rule.rank(
        "bridges", [m.rule.static(n, f"{i:064x}", r) for i, (n, r) in enumerate(results.items())]
    )
    return dict(results=results), dict(order=order, panel="bridges", selected=order[0]["name"])


def test_static_signs_and_order():
    force, selection = group()
    rows = list(m.static_rows(force, selection))
    assert len(rows) == 40 and sum(r["selected"] for r in rows) == 8
    assert {r["result"] for r in rows} == {"pass", "invalid", "low", "high", "return"}
    assert all(r["passed"] for r in rows[:8])
    invalid = next(r for r in rows if r["result"] == "invalid")
    assert invalid["angle_mdeg"] is invalid["realized_pN_nm"] is None
    for bad in (
        dict(order=selection["order"][::-1]),
        dict(selected="pick-1"),
        dict(order=selection["order"][:-1]),
    ):
        with pytest.raises(ValueError):
            list(m.static_rows(force, dict(selection, **bad)))
    force["results"]["pick-3"]["directions"][m.rule.SIGNS[0]]["along_mdeg"] = 20
    with pytest.raises(ValueError):
        list(m.static_rows(force, selection))


def test_real_written_signed_result():
    force = json.loads(Path("reports/restored-paths.json").read_bytes())
    pick = json.loads(Path("reports/light-drive-restored-choice.json").read_bytes())
    rows = list(m.static_rows(force, pick))
    assert len(rows) == 96 and sum(r["passed"] and r["selected"] for r in rows) == 6
    assert {r["sign"] for r in rows if r["selected"] and not r["passed"]} == {"26+", "26-"}
    assert math.isclose(max(r["angle_mdeg"] for r in rows if r["selected"]), 40.45347087890386)
    bad = deepcopy(force)
    bad["results"]["extra"] = next(iter(bad["results"].values()))
    with pytest.raises(ValueError):
        list(m.static_rows(bad, pick))


def test_carbon_selection_and_composition():
    from nanollm.gears import parts

    if not parts.REFERENCE.exists():
        pytest.skip("Build the reference drawings")
    from nanollm.workshop import cut_archive

    lab, _, _ = cut_archive.stock({"recipe": m.recipe.load()})
    force = json.loads(Path("reports/restored-paths.json").read_bytes())
    pick = json.loads(Path("reports/light-drive-restored-choice.json").read_bytes())
    rows = [m.candidate(lab, force, pick, i) for i in range(12)]
    assert len({v["follower_sha256"] for v in rows}) == 12
    library = m.MachineSet(lab, None, {v["drawing"]: v for v in rows})
    key = pick["selected"]
    driver, part = library.pair(key)
    assert len(part.xyz) == 10095 and part.signature() == pick["drawing"]["follower"]
    assert driver.mass_mDa + part.mass_mDa == 121998151
    assert len(library.follower(m.d.TARGET).xyz) == 10127
    assert math.isclose(m.polar(part), pick["drawing"]["moment_Da_A2"], rel_tol=1e-13)
    old = rows[0]["follower_sha256"]
    rows[0]["follower_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        library.pair(key)
    rows[0]["follower_sha256"] = old
    with pytest.raises(ValueError):
        library.release(dict(id=0), dict(id=1))
    pick["drawing"]["removed"].pop()
    with pytest.raises(ValueError):
        m.candidate(lab, force, pick, 0)
