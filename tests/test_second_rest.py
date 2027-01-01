"""Keep the reference state, the two return criteria and controls distinct."""

from __future__ import annotations

import copy
import gzip
import json

import numpy as np
import pytest

from atompile import second_rest as sc
from scripts.workshop import second_rest as run


@pytest.fixture(scope="module")
def sources():
    cfg = sc.plan()
    _, basis = run.inputs(cfg)
    return cfg, basis


def test_sources(sources, tmp_path):
    cfg, (part, frames, records, historical, info) = sources
    assert len(sc.pairs()) == 18
    assert set(historical) == set(sc.SIGNS) and len(historical) == 8
    assert len(frames["B"]) == len(part.numbers) == 10095
    assert sc.compare(cfg, frames["B"], records["B"], "resolved", frames, records)["shape"] == "B"
    assert sc.compare(cfg, frames["A"], records["A"], "resolved", frames, records)["shape"] == "A"
    assert records["B"]["energy_eV"] - records["A"]["energy_eV"] == pytest.approx(
        -0.01836903, abs=1e-8
    )
    start = {**frames, "B": frames["A"]}
    with pytest.raises(ValueError, match="starting state"):
        sc.freeze(cfg, part, start, records)
    path = tmp_path / "plan.json"
    path.write_bytes(sc.CONFIG.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed test"):
        sc.plan(path)
    assert "fields" in info


def test_endpoint():
    cfg = sc.plan()
    near = {"A": 0.2, "B": cfg["same_A"]}
    energy = {"A": -0.018, "B": -cfg["same_eV"]}
    assert sc.identify(cfg, near, energy, "resolved") == "B"
    assert sc.identify(cfg, near, energy, "unresolved") == "unknown"
    assert sc.identify(cfg, near, energy, "damaged") == "unknown"
    assert sc.identify(cfg, near, dict(energy, B=-1.01e-5), "resolved") == "other"
    assert sc.identify(cfg, dict(near, B=1.01e-5), energy, "resolved") == "other"
    with pytest.raises(ValueError, match="Indistinguishable"):
        sc.identify(cfg, dict(near, A=0), dict(energy, A=0), "resolved")
    with pytest.raises(ValueError):
        sc.identify(cfg, dict(near, A=np.nan), energy, "resolved")
    with pytest.raises(ValueError):
        sc.identify(cfg, near, dict(energy, B=np.inf), "resolved")
    with pytest.raises(ValueError):
        sc.compare(cfg, None, None, "resolved", {}, {})


def test_forces(sources):
    cfg, (part, frames, records, _, _) = sources
    x = frames["B"]
    payload = run.saved.encode(x.tobytes())
    result = sc.state(part, payload, records["B"])
    np.testing.assert_array_equal(x, result)
    bad = x.copy()
    bad[6046, -1] += 0.01
    with pytest.raises(ValueError):
        sc.state(part, run.saved.encode(bad.tobytes()), records["B"])
    with pytest.raises(ValueError):
        sc.state(part, payload, records["A"])
    with pytest.raises(ValueError):
        sc.state(part, payload, None)
    assert sc.state(part, None, None) is None
    assert cfg["states"]["B"] == records["B"]["state_sha256"]


def test_no_extra_credit():
    match = dict(shape="B")
    passed = dict(passed=True, valid=True, returns=True, along_mdeg=30)
    sample = {
        arm: {tag: dict(end=dict(match), load=dict(passed)) for tag in sc.TESTS}
        for arm in sc.ROUTES
    }
    sample["A"]["idle"]["end"]["shape"] = "A"
    sample["B"]["37+"]["load"].update(passed=False, along_mdeg=42)
    assert sc.summary(sample)["primary"]
    assert sc.summary(sample)["counts"]["B"]["passed"] == 7
    assert sc.summary(sample)["changes"]["37+"]["difference_mdeg"] == 12
    sample["B"]["idle"]["end"]["shape"] = "A"
    assert not sc.summary(sample)["primary"]
    sample["B"]["idle"]["end"]["shape"] = "B"
    sample["B"]["26+"]["end"]["shape"] = "other"
    assert not sc.summary(sample)["primary"]
    del sample["A"]["15-"]
    with pytest.raises(ValueError):
        sc.summary(sample)


def test_missing_point(sources):
    cfg, basis = sources

    def stop():
        return dict(record=None, audit=None, failure="stopped")

    x = dict(
        protocol=sc.PIN,
        start=cfg["states"]["B"],
        origin="B",
        test="idle",
        states=[None],
        trial=stop(),
    )
    idle = sc.evaluate(x, cfg, ("B", "idle"), *basis)
    assert idle["states"] == 0 and idle["end"]["shape"] == "unknown"
    with pytest.raises(ValueError):
        sc.evaluate(x, cfg, ("A", "idle"), *basis)
    x.update(
        test="26+",
        states=[None, None],
        trial=dict(points=[dict(load=535, change=None, entry=stop())], release=None),
    )
    result = sc.evaluate(x, cfg, ("B", "26+"), *basis)
    assert result["end"]["status"] == "missing" and not result["load"]["passed"]
    x["trial"]["release"] = stop()
    with pytest.raises(ValueError, match="failed solve"):
        sc.evaluate(x, cfg, ("B", "26+"), *basis)


def test_archive(tmp_path):
    p = tmp_path / "c.gz"
    p.write_bytes(gzip.compress(run.encode({"idle": "a"})))
    assert run.unpack(p) == {"idle": "a"}
    p.write_bytes(gzip.compress(b'{"idle": "a"}   '))
    with pytest.raises(ValueError):
        run.unpack(p)


def test_results(sources):
    if not run.OUT.exists() and not run.RAW.exists():
        pytest.skip("The repeated load tests have not been recorded")
    cfg, basis = sources
    actual = json.loads(run.OUT.read_bytes())
    assert actual["raw"] == run.digest(run.RAW) and actual["protocol"] == sc.PIN
    rows = run.unpack(run.RAW)
    report = sc.grade(cfg, rows, *basis)
    assert all(run.encode(q) == run.encode(actual[k]) for k, q in report.items())
    assert report["decision"]["counts"]["A"]["passed"] == 4
    wrong = copy.deepcopy(rows["A-26+"])
    wrong["trial"]["points"][0]["change"] += 0.001
    with pytest.raises(ValueError, match="control"):
        sc.evaluate(wrong, cfg, ("A", "26+"), *basis)
    other = dict(rows)
    other["B-26-"] = rows["B-26+"]
    with pytest.raises(ValueError):
        sc.grade(cfg, other, *basis)
