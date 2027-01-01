"""Matched start masks, paired subsets and early failure of malformed inputs."""

from __future__ import annotations

import json

import pytest

from atompile import brake_tolerance as m


def test_counts():
    assert m.COUNT["launches"]["measured"] == 8 * 128 * 2 * 5
    assert len(set(m.NAMES.values())) == 8
    assert m.NAMES["previous"] == "3322010133222233"
    assert m.ALLOWED == (5, 1.25) and m.LEVELS == (650, 787.5, 925, 1062.5, 1200)
    assert m.PINS["recipe"] == m.gear.tooth_recipe.PIN
    assert m.PINS["limits"] == m.loads.PIN and m.PINS["cold"] == m.cold.PIN
    with pytest.raises(ValueError):
        m.require({}, {})


def test_contrast(monkeypatch):
    data = [
        ("cold", 0, 31),
        ("previous", 0, 31),
        ("cold", 1, 31),
        ("previous", 1, 4),
        ("cold", 2, 3),
        ("previous", 2, 31),
        ("cold", 3, 1),
        ("previous", 3, 4),
    ]

    def provider(*args):
        for k, i, t in data:
            yield dict(role=k, start=i, together=t)

    monkeypatch.setattr(m.joined, "rows", provider)
    assert m.contrast(None, "previous", "cold") == dict(
        before=2, after=2, common=[0], gains=[1], losses=[2]
    )
    assert m.contrast(None, "previous", "cold", [925]) == dict(
        before=4, after=2, common=[0, 1], gains=[], losses=[2, 3]
    )
    assert m.contrast(None, "previous", "cold", [650, 787.5])["gains"] == [1]
    for values in ([925] * 2, [], [650, 626], 1, [True]):
        with pytest.raises(ValueError):
            m.contrast(None, "previous", "cold", values)
    for roles in (("a", "cold"), ("cold", "cold")):
        with pytest.raises(ValueError):
            m.contrast(None, *roles)


def test_reading_filter(monkeypatch):
    sample = dict(role="equal", step_fs=1.25, brake_pN_nm=1062.5, start=123, passed=False)
    monkeypatch.setattr(m.joined, "rows", lambda *x: iter([sample]))
    assert list(m.flights(None, "equal", brake=1062.5, start=123, step=1.25)) == [sample]
    assert not list(m.flights(None, step=5))
    for args in (
        dict(step=True),
        dict(role="unknown"),
        dict(start=False),
        dict(start=128),
        dict(brake=988),
    ):
        with pytest.raises(ValueError):
            list(m.flights(None, **args))


def test_coverage():
    all_pass = {k: dict(ok=True) for k in m.loads.CODE}
    one = [{p: dict(all_pass) for p in m.loads.PANELS} for _ in m.LEVELS]
    one[0]["5fs"][m.loads.CODE[3]] = dict(ok=False)
    one[4]["1.25fs"][m.loads.CODE[3]] = dict(ok=False)
    one[2]["1.25fs"][m.loads.CODE[4]] = dict(ok=False)
    rows = list(m.coverage(dict.fromkeys(m.ROLES, one)))
    assert len(rows) == 1024 and len({(r["role"], r["start"]) for r in rows}) == 1024
    assert (rows[3]["at_5fs"], rows[3]["at_1p25fs"], rows[3]["together"]) == (30, 15, 14)
    assert rows[3]["split_count"] == 2 and rows[3]["nominal"] and not rows[3]["all_five"]
    assert rows[2]["all_five"] and not rows[4]["nominal"]


def test_paired_reference_documents():
    from pathlib import Path

    tables = {}
    for k in ("primary", "second"):
        tables[k] = json.loads(Path("reports", m.PLANS[k] + ".json").read_bytes())
    summary = m.summary(tables)
    assert [r["nominal"] for r in summary.values()] == [111, 118, 119, 118, 116, 116, 120, 118]
    assert [r["robust"] for r in summary.values()] == [81, 69, 71, 70, 67, 72, 78, 77]
    for row in summary.values():
        mask = (1 << 128) - 1
        for n, h in zip(row["levels"], row["masks"], strict=True):
            assert int(h, 16).bit_count() == n
            mask &= int(h, 16)
        assert mask.bit_count() == row["robust"] and f"{mask:032x}" == row["shared"]
