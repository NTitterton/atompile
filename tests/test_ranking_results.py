"""Paired scores on unequal families and identical prompts hiding different states."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import ranking_results as r


@pytest.fixture(scope="module")
def experiment():
    rows = []
    props = [dict(features=[2, 1, 150, 0, 22, 151, 0, j, 2 * j, j]) for j in (3, 1, 0, 5, 4, 2)]
    for label in (*r.GROUPS, *r.GROUPS[:2], r.GROUPS[0]):
        branch, seed = label.split(".")
        rows.append(
            dict(
                branch=branch,
                seed=int(seed),
                id=str(len(rows)),
                pair_mDa=112000000,
                spring_A2=10.0,
                options=props,
            )
        )
    n = len(rows)
    matrices = np.ones((n, 7, 16))
    matrices[:, 1, :] = 0.998
    matrices[:, 2, :8] = 1.003
    matrices[:, 3, 8:] = 1.01
    matrices[:, 4, 1:8] = 1.001
    matrices[0, 2, :8] = 0.99
    training = dict(ridge=[0.0] * 26, ordinal=[0.0] * 34)
    obs = [r.g.observe(row) for row in rows]
    doc = dict(views={}, duplicates={}, controls=r.c.controls(obs, training))
    data = {}
    for view in r.c.VIEWS:
        raw = {}
        for name in r.c.PLAYERS:
            if view == "original":
                item = np.zeros((n, 14 if name == "base" else 8 if name in r.c.TESTERS else 6))
                item[:, 0] = 1
            else:
                z = np.zeros((n, 6, 14))
                if name.endswith("-league"):
                    desired = 1 if view == "plain" else 2
                    if name.startswith(str(r.a.SEEDS[-1])):
                        desired = 0
                    z[:, r.c.rank.ordering(obs[0]).index(desired), 0] = 1.0
                if name in r.c.TESTERS:
                    z[:, :, 8] = 1.5
                item = r.c.compress(z, name)
            raw[name] = item.tolist()
        data[view] = raw
        doc["views"][view] = r.c.describe(view, obs, raw)
        doc["duplicates"][view] = r.c.duplicates(obs, view)
    return rows, matrices, training, doc, data


def test_all_panels(experiment):
    result = r.grades(*experiment)
    assert result["count"] == 9 and len(result["panels"]) == 6
    main = result["panels"]["main.2000"]
    assert main["attainable"] == 8 and main["zero"] == 1
    plain = main["results"]["plain.league"]
    assert plain["score"] == pytest.approx(16 / 27)
    assert plain["all"] == pytest.approx(16 / 27)
    assert plain["any_weaker"] == pytest.approx(11 / 27)
    assert plain["choices"] == [9, 18, 0, 0, 0, 0]
    assert main["results"]["random"]["score"] == pytest.approx(8 / 54)
    assert main["results"]["original.league"]["score"] == 0
    assert main["results"]["oracle"]["score"] == pytest.approx(8 / 9)
    p = result["primary"]
    assert p["improved"] == 8 and p["worse"] == 0 and p["ties"] == 1
    assert p["change"] == pytest.approx(16 / 27)
    assert p["runs"] == pytest.approx([8 / 9, 8 / 9, 0])
    assert p["groups"][r.GROUPS[0]]["change"] == pytest.approx(4 / 9)
    assert p["balanced"] == pytest.approx((4 / 9 + 5 * 2 / 3) / 6)
    assert main["tester"]["plain"]["2731503"]["greedy"] == pytest.approx(1 / 9)
    assert main["tester"]["plain"]["2731503"]["frequency"] == [0, 0, 9, 0, 0, 0, 0, 0]
    assert [v["disagree"] for v in main["aliases"]["plain"]] == [0, 8, 0, 0, 0, 0]
    assert not any(main["aliases"]["ranked"][1]["designer_spread"].values())
    assert result["panels"]["shift.5000"]["results"]["ranked.league"]["score"] == pytest.approx(
        2 / 3
    )
    assert result["panels"]["main.5000"]["informative"] == 0
    assert result["panels"]["main.500"]["results"]["net"]["score"] == pytest.approx(7 / 16)


@pytest.mark.parametrize(
    "key", ["rows", "players", "controls", "aliases", "edits", "groups", "cutoff"]
)
def test_mismatch(experiment, key):
    rows, values, fit, doc, data = deepcopy(experiment)
    if key == "rows":
        rows[0]["id"] = rows[1]["id"]
    elif key == "players":
        del data["original"]
    elif key == "controls":
        doc["controls"]["ordinal"][0] = 5
    elif key == "aliases":
        doc["duplicates"]["plain"] = []
    elif key == "edits":
        doc["views"]["ranked"]["choices"]["2731504-league"][2] = 4
    elif key == "groups":
        rows[2]["branch"] = "onceagain"
    else:
        values[1, 1, 1] = 1.002
    with pytest.raises(ValueError):
        r.grades(rows, values, fit, doc, data)
