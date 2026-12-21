"""Recover hydrogen evaluation and compare the command's sign convention with a real file."""

import csv
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm import cli


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("hydrogen_directions"), importlib.import_module(
        "hydrogen_evaluate"
    )


def test_measurements_are_by_site_and_include_all_controls(scripts):
    d, evaluate = scripts
    models, fit = d.fit.locked()
    path = Path("reports/hydrogen-evaluation")
    info = json.loads(path.with_suffix(".json").read_bytes())
    assert info["model"] == fit["model"]
    assert info["fit"] == digest(d.fit.FIT)
    assert info["csv"] == digest(path.with_suffix(".csv"))
    assert evaluate.table(info["scores"]) == path.with_suffix(".csv").read_text()
    for split, s in info["scores"].items():
        total = s["overall"]
        n = total["sites"]
        assert n == fit["cfg"]["sites"][split]
        for group in ("source", "range"):
            sub = list(s[group].values())
            for k in ("sites", "directions"):
                assert sum(i[k] for i in sub) == total[k]
            for arm in (*models, "zero"):
                a = total["arms"][arm]
                for k in ("direction_given", "positive"):
                    assert sum(i["arms"][arm][k] for i in sub) == a[k]
                for k in ("mean_error", "component_mae", "cosine", "weighted_error2", "rms_error"):
                    w = "directions" if k == "cosine" else "sites"
                    power = 2 if k == "rms_error" else 1
                    assert all((i["arms"][arm][k] is None) == (i[w] == 0) for i in sub)
                    weighted = sum(i["arms"][arm][k] ** power * i[w] for i in sub if i[w])
                    assert weighted / total[w] == pytest.approx(a[k] ** power, abs=1e-10)
    test = info["scores"]["test"]
    assert test["overall"]["difference"] == pytest.approx(-0.12282704504656)
    assert len(test["source"]) == 18 and all(s["difference"] < 0 for s in test["source"].values())
    assert (
        sum(
            s["arms"]["zero"]["mean_error"] < s["arms"]["angular"]["mean_error"]
            for s in test["source"].values()
        )
        == 6
    )


def test_all_hydrogen_decisions_against_the_six_projections(scripts):
    d, _ = scripts
    path = Path("reports/hydrogen-directions")
    info = json.loads(path.with_suffix(".json").read_bytes())
    assert info["model"] == digest(d.fit.MODEL)
    assert info["csv"] == digest(path.with_suffix(".csv"))
    with path.with_suffix(".csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({q["id"] for q in rows}) == len(rows) == 512
    for q in rows:
        for k in d.local_axes.ACTIONS:
            q[k] = float(q[k])
        v = np.array([q[k] for k in "ACE"])
        assert np.linalg.norm(v) == pytest.approx(1.0)
        assert np.allclose(d.local_axes.SIGNED @ v, [q[k] for k in "ABCDEF"])
        assert d.best(v) == q["answer"]
    for k, r in d.aggregate(rows).items():
        assert info[k] == r
    assert info["all"]["actors"]["angular_prompt"]["correct"] == 437
    assert info["all"]["missing"] == 0 and info["all"]["rounding"] == 4


def test_query_damped_hydrogen(tmp_path, capsys):
    dest = tmp_path / "force.json"
    xyz = "examples/contacts/h15558-2-damped.xyz"
    base = ["hydrogen", xyz, "--center", "28", "--relative-to", "7"]

    def run(*argv):
        cli.run(cli.parser().parse_args([*base, *argv]))
        return json.loads(capsys.readouterr().out)

    r = run("--report", str(dest))
    assert r == json.loads(dest.read_bytes())
    assert r["choice"] == "away"
    assert r["projected_away_ev_a"] == pytest.approx(0.04706016)
    assert r["delta_ev"]["away"] == pytest.approx(-0.0004270701)
    assert r["delta_ev"]["toward"] == pytest.approx(0.00046972484)
    for arm in ("angular", "pair", "small", "omit"):
        q = run("--distance", "0.000001", "--arm", arm)
        numeric = (q["delta_ev"]["toward"] - q["delta_ev"]["away"]) / 2e-6
        assert numeric == pytest.approx(q["projected_away_ev_a"], abs=1e-7)
    with pytest.raises(FileExistsError):
        run("--report", str(dest))
    for args in (
        ("--center", "20"),
        ("--relative-to", "28"),
        ("--relative-to", "-1"),
        ("--distance", "nan"),
        ("--distance", "1.4"),
    ):
        with pytest.raises(ValueError):
            run(*args)
