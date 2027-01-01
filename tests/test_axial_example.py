"""The neighbour analysis compares the same positions and directions."""

import csv
import json
import runpy
import sys
from collections import Counter

import pytest

a = runpy.run_path("examples/assembly/axial.py")
read = a["read"]
pairs = a["neighbours"]
steps = a["STEPS"]


def test_all_even_starts():
    table = read()
    assert sum(map(len, table.values())) == 68
    assert sum(not v for v in table.values()) == 118
    assert Counter(s for v in table.values() for _, s in v) == {
        "cold_forward": 27,
        "cold_reverse": 41,
    }
    assert not table[79.5, -5.75]
    assert {s for s in table[80.25, -5]} == {(i, "cold_forward") for i in (0, 2, 8, 10, 12, 14)}


def test_shared_does_not_change_start_or_interpolate():
    table = read()
    actual = []
    for offsets in steps.values():
        groups = dict(pairs(table, offsets))
        actual.append(
            (len(groups), sum(map(bool, groups.values())), sum(map(len, groups.values())))
        )
    assert actual == [(136, 7, 9), (108, 5, 6), (119, 3, 3), (81, 0, 0), (96, 0, 0)]
    z = dict(pairs(table, steps["axial +1"]))
    assert (80.25, -5.75) not in z and (80.25, -7) not in z
    assert z[80.25, -5] == {(2, "cold_forward")}
    x = dict(pairs(table, steps["span +/-0.25"]))
    assert x[80.25, -5] == {(0, "cold_forward")}
    assert (80.5, -5) not in x


def test_opposite_direction_is_not_a_shared_pass():
    tiny = {(80, -5): {(0, "cold_reverse")}, (80.25, -5): {(0, "cold_forward")}}
    assert dict(pairs(tiny, steps["span +0.25"])) == {(80, -5): set()}


@pytest.mark.parametrize("issue", ["direction", "placement", "partial", "count", "both"])
def test_bad_table(issue):
    d = json.loads(a["SCORES"].read_bytes())
    top = d["ranking"][0]
    if issue == "direction":
        top["passed"][0][1] = "reverse"
    elif issue == "placement":
        d["ranking"][1] = top
    elif issue == "partial":
        d["ranking"].pop()
    elif issue == "count":
        top["passed"].append(top["passed"][0])
    else:
        top["both"] = [0]
    with pytest.raises(ValueError):
        a["check"](d)


def test_pin(tmp_path):
    p = tmp_path / "other.json"
    p.write_bytes(a["SCORES"].read_bytes() + b" ")
    with pytest.raises(ValueError, match="published"):
        read(p)


def test_export_distinguishes_absence(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["axial.py", "--csv"])
    a["main"]()
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert len(rows) == 2448
    assert Counter(r["four corners"] for r in rows) == {"": 912, "0": 1536}
    assert sum(r["span +/-0.25"] == "1" for r in rows) == 3
    assert all(r["passes"] == "1" for r in rows if r["span +/-0.25"] == "1")


def test_reader(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["axial.py", "--at", "80.25", "-5"])
    a["main"]()
    text = capsys.readouterr().out
    assert "0F 2F 8F 10F 12F 14F" in text and "unmeasured" in text
    monkeypatch.setattr(sys, "argv", ["axial.py", "--at", "80.25", "-6"])
    with pytest.raises(SystemExit, match="2"):
        a["main"]()
