"""Recover every displayed cut, atom and bond directly from the comparison page."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest


def test_page(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import path_view as view

    data = view.FILE.read_text()
    pack = json.loads(data.split('id="data">')[1].split("</script>")[0])
    assert len(pack["items"]) == 10
    plan = view.trials.design.locked(view.PIN)
    report, source = view.views(plan, pack["source"] is not None)
    assert view.build(source) == data
    assert json.loads(view.SUMMARY.read_bytes()) == report
    assert "fetch(" not in data and "XMLHttpRequest" not in data and "script src=" not in data
    stock = view.s.c.stock()[1]

    def read(raw, kind):
        return np.frombuffer(base64.b64decode(raw, validate=True), dtype=kind)

    positions = read(pack["base"]["xyz"], "<f8").reshape(-1, 3)
    numbers = read(pack["base"]["element"], "u1")
    edges = read(pack["base"]["links"], "<u2").reshape(-1, 2)
    for key, item in pack["items"].items():
        cut = plan["nominees"][item["tag"]]
        expected = stock.build(cut["removed"]).part
        keep = np.ones(len(numbers), dtype=bool)
        keep[read(item["missing"], "<u2")] = False
        cap = read(item["caps"], "<f8").reshape(-1, 3)
        xyz = np.vstack((positions[keep], cap))
        z = np.r_[numbers[keep], np.ones(len(cap))]
        assert np.array_equal(expected.atoms.xyz, xyz)
        assert np.array_equal(expected.atoms.numbers, z)
        assert len(z) == item["atoms"]
        lookup = np.flatnonzero(keep)
        original = np.searchsorted(lookup, edges[keep[edges].all(1)])
        links = np.column_stack((read(item["neighbors"], "<u2"), np.arange(len(lookup), len(z))))
        assert np.array_equal(expected.bonds, np.vstack((original, links)))
        assert item["bonds"] == len(expected.bonds)
        assert item["spanning"] == len(item["regions"])
        assert np.isclose(sum(item["gaps_deg"]), 360, rtol=0, atol=1e-10)
        assert sorted(i for r in item["regions"] for i in r["sites"]) == cut["removed"]
        assert (
            len(item["regions"])
            == {
                "ring2": 6,
                "ring4": 4,
                "ring6": 4,
                "ring8": 6,
                "ring10": 4,
                "free2": 6,
                "free4": 12,
                "free6": 12,
                "free8": 9,
                "free10": 8,
            }[key]
        )
    assert max(pack["items"]["free6"]["gaps_deg"]) < 32
    assert max(pack["items"]["free8"]["gaps_deg"]) > 62


def test_region_membership(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import path_view as view

    stock = view.s.c.stock()[1]
    used = stock.sites[:2].tolist()
    for bad in [[], [-1], used[::-1], [used[0], used[0]], [len(stock.z)]]:
        with pytest.raises(ValueError):
            view.analyze(stock, bad)
    for bad in ([65536], [-1], [0.125]):
        with pytest.raises(ValueError):
            view.packed(bad, "u2")
    with pytest.raises(ValueError):
        view.build({"invalid": "</script>"})
