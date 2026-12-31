"""Retain counterexamples and compare forces only where all required paths exist."""

import numpy as np
import pytest

from atompile import contact_preparation as m


def mock():
    rows = []
    frozen = []
    for i, (source, j, direction, alignment, name) in enumerate(m.score.poses()):
        fields = dict(
            id=i, source=source, drawing=name, position=j, direction=direction, alignment=alignment
        )
        rows.append(
            dict(**fields, rigid_nN=3.0, held_nN=1.0, flags=[], valid=True, relaxed_sha256="a" * 64)
        )
        frozen.append(dict(**fields, B_nN=2.0, flags=[]))
    return rows, frozen


def test_signs():
    assert m.matched(3.0, 7.0, 1.0)["A_minus_B_nN"] == -4.0
    a = m.matched(0.0, 1.0, 8.0)
    assert a["B_minus_C_nN"] == -7.0 and a["A_minus_C_nN"] == -8.0
    assert m.matched(0.0, None, 0.0) is None
    with pytest.raises(ValueError):
        m.matched(3.0, -3.0, 2.0)
    with pytest.raises(ValueError):
        m.matched(3.0, float("nan"), 2.0)


def test_exclusions():
    assert m.exclusions(None) == ["overlap"]
    assert m.exclusions(dict(reactive=0, gap=0.68)) == []
    assert m.exclusions(dict(reactive=1, gap=0.65)) == ["reactive", "gap"]
    row = mock()[0][0]
    assert m.measurement({}, row, None, 0, None)["B_nN"] is None
    with pytest.raises(ValueError):
        m.measurement({}, row, None, 0, {})


def test_common_rows():
    a, b = mock()
    a[0].update(held_nN=None, flags=["stop"], valid=False, rigid_nN=130)
    b[0]["B_nN"] = 60.0
    b[4].update(B_nN=None, flags=["gap"])
    result = m.summarize(a, b)
    assert result["valid"] == 255 and result["triples"] == 254
    assert len(result["groups"]) == 8
    g = result["groups"]["both-34-042/both-34-042/unloaded"]
    assert g["matched"] == 30 and not g["complete"]
    assert g["missing"] == [dict(id=0, reasons=["C_stop"]), dict(id=4, reasons=["B_gap"])]
    assert g["available"]["A_nN"]["summary"]["mean"] == 3.0
    assert g["available"]["B_nN"]["summary"]["mean"] == 2.0
    assert g["available"]["A_minus_B_nN"]["positive"] == 30
    assert all(v["complete"] for v in result["groups"].values() if v != g)


def test_empty_group():
    a, b = mock()
    for i in m.selection():
        b[i].update(flags=["reactive"], B_nN=None)
    g = m.summarize(a, b)["groups"]["both-34-042/both-34-042/middle"]
    assert g["available"]["B_nN"]["summary"] is None and not g["complete"]


def test_schedule():
    a, b = mock()
    assert m.selection() == list(range(0, 128, 2))
    assert len(list(m.reviewed(a, b))) == 256
    with pytest.raises(ValueError):
        m.summarize(a, b[1:] + b[:1])
    with pytest.raises(ValueError):
        m.summarize(a[:-1], b[:-1])
    b[0]["B_nN"] = None
    with pytest.raises(ValueError):
        m.summarize(a, b)


def test_same_shape():
    u = np.zeros((3, 3))
    q = u.copy()
    q[2, 1] = m.TOLERANCE
    d = m.differences(u, q, 1.0, 1.25, -234.0, -231.0)
    assert d["same"] and d["different"] == 0
    assert d["force_difference_nN"] == 0.25 and d["energy_difference_eV"] == 3.0
    q[2, 2] = m.TOLERANCE
    e = m.differences(u, q, 1, 1, -2, -2)
    assert not e["same"] and e["different"] == 1 and e["largest_pair_index"] == 2
    with pytest.raises(ValueError):
        m.differences(u, q[:2], 1, 2, 0, 0)


def test_retain_both_flags():
    a, b = mock()
    a[4].update(valid=False, flags=["stop"], held_nN=None)
    b[4].update(flags=["gap"], B_nN=None)
    assert m.endpoint(a[4], b[4], None) == ["B_gap", "C_stop"]
    with pytest.raises(ValueError):
        m.endpoint(a[4], b[4], {})
    with pytest.raises(ValueError):
        m.endpoint(a[1], b[1], None)
    with pytest.raises(ValueError):
        m.endpoint(a[0], b[0], None)


def test_stopped():
    a, b = mock()
    rows = []
    for i in m.selection():
        failed = dict(stop="test", state=None, flags=["stop"])
        rows.append(
            dict(
                **m.label(a[i]),
                previous=a[i]["relaxed_sha256"],
                answer=failed,
                delta=None,
                flags=["D_stop"],
            )
        )
    d = m.compare(a, b, rows)
    assert d["attempted"] == 64 and d["finished"] == d["valid"] == 0
    rows[0]["flags"] = []
    with pytest.raises(ValueError):
        m.compare(a, b, rows)
