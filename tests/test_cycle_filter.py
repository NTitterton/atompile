"""Check the nominal gate, hidden contrasts, chronological order and portable receipts."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import pyarrow as pa
import pytest

from atompile import cycle_filter as portable
from atompile.fetch import atomic_json, digest
from nanollm.revision import filter_report as f
from nanollm.revision import nominal as n


def experiment():
    study = dict(n.q.read(n.CONFIG), per_cell=1, draws=32)
    actions = [f"0{j}0" for j in range(5)]
    rows, warm, stress = [], {}, {}
    for i in range(24):
        selected = {
            f"{name}-{j + 1}": dict(move=code, short=0.8 - j * 0.2)
            for name in n.METHODS
            for j, code in enumerate(actions)
        }
        rows.append(
            dict(id=f"r{i}", brief=dict(mesh="a", pitch=18, load=i), slot=0, selected=selected)
        )
        for j, code in enumerate(actions):
            warm[i, code] = dict(nominal=dict(admissible=j == 2), half_step=dict(admissible=j == 1))
            stress[i, code] = {
                case: dict(admissible=(k < j), delivery_fraction=0.75)
                for k, case in enumerate(study["challenge"])
            }
    plan = dict(study=study, requests=rows)
    lock = n.lock_choices(plan, {}, warm)
    return plan, lock, warm, stress


def test_decisions_from_one_nominal_probe():
    plan, lock, warm, stress = experiment()
    table = pa.Table.from_pylist(
        list(f.decisions(plan, lock, warm, stress)), schema=portable.CHOICES
    )
    assert table.num_rows == 144
    first = table.to_pylist()[0]
    assert [first[k] for k in f.ARMS] == ["000", "020", "030"]
    assert first["hidden_passes"] == [0, 1, 2, 3, 3]
    assert first["hidden_delivery"] == [0, 0.25, 0.5, 0.75, 0.75]
    report = f.summarize(plan, lock, warm, stress, {})
    assert report["primary"]["difference"] == report["primary"]["p05"] == 0.5
    assert report["primary"]["wins"] == 24
    assert report["policies"]["self_play"]["hindsight"]["all_three"] == 24
    assert report["policies"]["blind"]["filtered"]["passed"] == 48
    assert report["refinement"]["changed"] == 48
    assert report["filtered_self_play_minus"]["editor"]["delivery"]["difference"] == 0


@pytest.mark.parametrize("change", ("choice", "score", "missing", "extra", "group"))
def test_different_hidden_grid(change):
    plan, lock, warm, stress = experiment()
    if change == "choice":
        lock["decisions"][0]["editor"]["filtered"] = "030"
    if change == "score":
        stress[4, "030"]["far"]["delivery_fraction"] = float("nan")
    if change == "missing":
        del stress[0, "010"]["reverse"]
    if change == "extra":
        stress[2, "010"]["half_step"] = {}
    if change == "group":
        plan["requests"][2]["brief"]["load"] = 3
    with pytest.raises(ValueError):
        f.summarize(plan, lock, warm, stress, {})


def test_hindsight_changes_without_affecting_selection():
    plan, lock, warm, stress = experiment()
    before = next(f.decisions(plan, lock, warm, stress))
    stress[0, "040"]["near"]["delivery_fraction"] += 1e-10
    after = next(f.decisions(plan, lock, warm, stress))
    assert before["hindsight"] == "030" and after["hindsight"] == "040"
    assert before["filtered"] == after["filtered"] == "020"


def test_roundtrip_records(monkeypatch, tmp_path):
    calls = []

    def validate(cfg, req, code, *, existing):
        calls.append((req["id"], code))
        assert set(existing) == set(cfg["cases"])
        return existing

    monkeypatch.setattr(portable.transfer, "session", validate)
    req = dict(id="sensor/α", selected={"model": dict(move="222"), "other": dict(move="222")})
    phase = dict(requests=[req], config=dict(cases=dict(nominal={})))
    atomic_json(tmp_path / "recipe.json", phase)
    rec = dict(
        recipe=digest(tmp_path / "recipe.json"),
        id=req["id"],
        action="222",
        build={"platform": "test"},
        cases=dict(nominal=dict(steps=12, x=1.25)),
    )
    atomic_json(tmp_path / "runs/000-222.json", rec)
    result = {(0, "222"): rec["cases"]}
    proof = n.attest(tmp_path, result, {0: rec["build"]})
    assert proof["motions"] == hashlib.sha256(portable.fingerprint(rec).encode()).hexdigest()
    lines = [json.dumps([0, "222", rec["cases"]])]
    assert portable.measured_phase(iter(lines), phase, proof) == result
    assert calls == [("sensor/α", "222")]
    for attr in ("motions", "recipe", "steps", "trials", "distinct", "build"):
        bad = deepcopy(proof)
        bad[attr] = None
        with pytest.raises(ValueError, match="disagrees"):
            portable.measured_phase(iter(lines), phase, bad)
    for bad in ([], [lines[0].replace("222", "333")], [lines[0].replace("1.25", "1.26")]):
        with pytest.raises(ValueError):
            portable.measured_phase(iter(bad), phase, proof)


def test_release_needs_parent(tmp_path):
    with pytest.raises(ValueError, match="revision"):
        portable.add_release(SimpleNamespace(files={}), tmp_path, None)
    with pytest.raises(ValueError, match="filter outputs"):
        atomic_json(tmp_path / "manifest.json", {})
        portable.check(tmp_path)
