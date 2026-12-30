"""Exercise the finalist reader on previously published controls and known stops."""

import gzip
import json
from types import SimpleNamespace

import pytest

from scripts.workshop import measure_exchange as trial

study, api = trial.study, trial.api


def controls():
    sources = study.settings()["sources"]
    limits = trial.lab.settings(sources[str(trial.lab.panel.SPEC)])["limits"]
    head = dict(protocol=study.PIN, limits=limits)
    selected = study.read(study.SELECT, trial.digest(study.SELECT))
    loads = json.loads(trial.lab.AUDIT.read_bytes())["states"]
    released = json.loads(trial.sim.CHECKED.read_bytes())["states"]
    items = []
    rows = {}
    for i, q in enumerate(selected["parents"]):
        uid = q["id"] + ".parent"
        old = loads[uid]
        assert old["record"]["carbon_sha256"] == q["parent"]
        key = f"{i}-0000"
        rec = dict(
            **old["record"],
            tag=key,
            inputs=head,
            move=0,
            audit=old["checks"],
            releases=released["direct." + uid],
        )
        items.append(
            dict(
                id=q["id"],
                moves=dict.fromkeys(api.METHODS, 0),
                changes={"0": dict(carbon_sha256=q["parent"])},
            )
        )
        rows[key] = dict(measurement=rec, spring=[0] * api.t.COLUMNS)
    return dict(rules=study.PIN, distinct=6, submitted=items), selected, head, rows


def test_recovering_the_known_zero_gain_controls():
    args = controls()
    res = trial.score(*args)
    assert len(res["drawings"]) == 6
    assert res["primary"]["tied"] == list(range(6))
    assert all(d["gains"] == [0] * 4 for d in res["drawings"].values())
    assert all(m["returned"] == 5 and m["passed"] == 0 for m in res["methods"].values())
    assert trial.score(*json.loads(trial.encode(args))) == res
    plan, selected, head, rows = args
    row = rows["1-0000"]["measurement"]
    row.update(measurement=None, failure=trial.lab.FAILURES[0], releases=None)
    res = trial.score(*args)
    assert res["methods"]["base"]["returned"] == 4
    assert res["drawings"]["1-0000"]["status"] == "stopped"
    row["pair_mDa"] += 1
    with pytest.raises(ValueError, match="finalist"):
        trial.score(plan, selected, head, rows)


def test_stops_and_repeated_worker(tmp_path, monkeypatch):
    header = {"probe": 1}
    tag = "0-0002"
    menu = dict(id="previous", pair_mDa=123)
    job = tag, menu, {}, dict(move=2, carbon_sha256="0" * 64), [0, 4], {}
    args = SimpleNamespace(mode="measure", root=tmp_path, reserve_gb=12, library=None)
    for mode in trial.MODES:
        (tmp_path / mode).mkdir()
    calls = []

    def stopped(*_):
        calls.append(args.mode)
        raise ValueError(trial.lab.FAILURES[0])

    def budget(root, reserve, size):
        assert root == tmp_path / args.mode and reserve == 12 and size == 12_000_000

    monkeypatch.setattr(trial.study.g, "BUDGET", budget)
    monkeypatch.setattr(trial, "rotor", lambda _: None)
    monkeypatch.setattr(trial.p, "measure", stopped)
    task = (args, header, job)
    assert trial.work(task) == tag
    assert trial.work(task) == tag
    args.mode = "repeat"
    assert trial.work(task) == tag
    assert calls == list(trial.MODES)
    path = tmp_path / "repeat" / tag
    assert trial.inspect(path, job, header, None, again=True)["audit"]["partial"] == 0
    with pytest.raises(ValueError, match="work item"):
        trial.inspect(path, job, {"probe": 0}, None, again=False)
    (path / "loads" / "zero.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="partial"):
        trial.work(task)


def test_unexpected_failures_are_not_trial_outcomes(tmp_path, monkeypatch):
    def bug(*_):
        raise ValueError("unexpected error")

    monkeypatch.setattr(trial, "rotor", lambda _: None)
    monkeypatch.setattr(trial.p, "measure", bug)
    job = "0-0001", dict(id="q", pair_mDa=1), {}, dict(move=1, carbon_sha256="x"), [1, 5], {}
    with pytest.raises(ValueError, match="unexpected error"):
        trial.experiment(tmp_path, job, {}, None)
    assert not (tmp_path / "entry.json").exists()


def test_archive_is_bounded_and_canonical(tmp_path, monkeypatch):
    path = tmp_path / "results.gz"
    monkeypatch.setattr(study, "RAW", path)
    body = trial.encode({"foo": 2, "bar": 1})
    path.write_bytes(gzip.compress(body))
    assert trial.read() == dict(foo=2, bar=1)
    path.write_bytes(gzip.compress(body + b" "))
    with pytest.raises(ValueError, match="Noncanonical"):
        trial.read()
    monkeypatch.setattr(trial, "LIMIT", 100)
    path.write_bytes(gzip.compress(b"a" * 2000))
    with pytest.raises(ValueError, match="Oversized"):
        trial.read()
    (tmp_path / "linked").symlink_to(path)
    with pytest.raises(ValueError, match="real trial"):
        trial.inventory(tmp_path)


def test_results_match_submitted_choices():
    if not study.REPORT.exists():
        pytest.skip("No measured candidates yet")
    out = json.loads(study.REPORT.read_bytes())
    pin = out["inputs"]["plan"]
    plan = study.read(study.PLAN, pin)
    inputs = trial.conditions(pin)
    assert inputs == out["inputs"]
    assert trial.digest(study.RAW) == out["raw"]
    assert trial.digest(trial.springs.REPORTS["test"]) == out["spring"]
    assert plan["choices"] == out["choices"]
    selected = study.read(study.SELECT, out["selection"])
    results = trial.score(plan, selected, inputs, trial.read())
    assert all(out[k] == v for k, v in results.items())
    assert out["primary"]["cases"] == 6
    assert len(out["drawings"]) == plan["distinct"]
