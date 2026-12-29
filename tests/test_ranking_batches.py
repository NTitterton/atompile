"""Probe batch sensitivity without loading the language model."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atompile import ranking_batches as b


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import ranking_batches

    return ranking_batches


def test_layout():
    n = len(b.SAMPLE)
    assert len(set(b.SAMPLE)) == n == 32 and 0 in b.SAMPLE and 334 in b.SAMPLE
    ids = b.schedule(n, "menu")
    assert np.array_equal(b.schedule(n, "one"), ids)
    x = b.schedule(n, "mixed").reshape(-1, 6)
    assert np.array_equal(x.ravel()[np.argsort(x.ravel())], ids)
    assert np.array_equal(x % 6, ids.reshape(-1, 6) % 6)
    assert all(len(set(row // 6)) == 6 for row in x)
    with pytest.raises(ValueError):
        b.schedule(4, "mixed")
    with pytest.raises(ValueError):
        b.schedule(8, "new")


@pytest.fixture
def mock(driver):
    d = driver
    rows, _, doc, raw = d.v.sealed(d.digest(d.k.DECISIONS))
    obs = [b.c.game.observe(rows[i]) for i in b.SAMPLE]
    choices = {}
    for view in b.c.rank.VIEWS:
        ref = d.fields(b.SAMPLE, raw[view])
        isolated = {key: np.zeros_like(x).tolist() for key, x in ref.items()}
        groups = b.repeated(obs, view)
        notes = dict(states="mock", inputs="sample", equal=[True] * len(groups))
        choices[view] = dict(
            notes={mode: notes for mode in ("menu", "one", "mixed")},
            readings={
                x + "." + y: (isolated if (x, y) == ("one", "one") else ref)
                for x, y in b.CONDITIONS
            },
        )
        assert len(groups) == (3 if view == "plain" else 2)
    return dict(
        model="untrained",
        choices=d.digest(d.k.DECISIONS),
        indices=list(b.SAMPLE),
        views=choices,
        script=d.digest(Path(d.__file__)),
        scorer=d.digest(Path(b.__file__)),
    )


def test_grade(driver, mock):
    out = driver.grade("untrained", mock)
    for view in out["views"].values():
        for actor in view["actions"]["menu.menu"].values():
            assert actor["changed"] == [] and actor["nonidentical"] == 0
            assert len(actor["choices"]) == len(b.SAMPLE)
        for key in b.c.DESIGNERS:
            actor = view["actions"]["one.one"][key]
            assert not any(actor["spread"])
            assert actor["improved"] + actor["worse"] <= len(actor["changed"])
        assert view["actions"]["one.one"]["2731503-tester"]["choices"] == [0] * 32


def test_corruption(driver, mock):
    corrupt = deepcopy(mock)
    corrupt["views"]["plain"]["readings"]["menu.menu"]["base"][0][0][0] = 50
    with pytest.raises(ValueError, match="Canonical"):
        driver.grade("untrained", corrupt)
    lost = deepcopy(mock)
    del lost["views"]["ranked"]["readings"]["mixed.menu"]
    with pytest.raises(ValueError, match="Canonical"):
        driver.grade("untrained", lost)
    ratings = mock["views"]["plain"]["readings"]["one.one"]["base"][0]
    for slot in ratings:
        slot[0] = 2
    with pytest.raises(ValueError, match="isolated"):
        driver.grade("untrained", mock)


def test_repeated_tensor_check(driver):
    a = driver.torch.arange(18).reshape(3, 6)
    a[2] = a[1]
    assert driver.equal_rows(a, [[0, 2], [1, 2]]) == [False, True]
