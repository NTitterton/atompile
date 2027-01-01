import json
from copy import deepcopy

import pytest

from atompile import common_drive as a
from atompile.fetch import digest
from nanollm.workshop import common_drive as solver
from scripts.workshop import common_drive as run


def test_absent_seat_and_partial_contacts():
    raw = {"angle": None, "field": None, "error": "Unresolved initial load"}
    choice = solver.inspect(raw)
    r = a.check(None, {"dt_ps": 0.005}, choice, 13.0, "every2", 3)
    assert r["steps"] == 0 and r["first_failure"] == 1
    assert not r["ok"] and r["rejected"] == ["unseated"]
    for changed in [dict(raw, field=[]), dict(raw, error="undefined"), dict(raw, angle=0.0)]:
        with pytest.raises(ValueError):
            solver.inspect(changed)
    seated = dict(angle=0.02, error=None, field=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.88])
    theta, field, prep = solver.inspect(seated)
    assert theta == 0.02 and field[-1] == 0.88 and prep["extra_eV"] == 0.0
    assert prep["rejected"] == []
    with pytest.raises(ValueError):
        a.check(None, {}, (theta, field, prep), 1.0, "every2", 1)
    with pytest.raises(ValueError):
        a.check({"intervals": [1]}, {}, choice, 1.0, "every2", 3)


def test_resume_identity_and_reversed_trial(tmp_path):
    key = (a.TARGET, 1, 2, "5fs")
    item = dict(key=list(key), release={"angle": 0.2})
    for phase in run.PHASES:
        folder = tmp_path / phase
        folder.mkdir()
        path = run.path(folder, key)
        run.store.save(path, dict(run="ok", phase=phase, key=key, rows=item), run.LIMIT)
        run.closed(folder, [key])
        with pytest.raises(ValueError):
            run.read(tmp_path, phase, key, "changed")
        with pytest.raises(ValueError):
            run.closed(folder, [])
    assert run.both(tmp_path, key, "ok") == item
    mismatched = (a.TARGET, 1, 4, "5fs")
    for phase in run.PHASES:
        run.store.save(
            run.path(tmp_path / phase, mismatched),
            dict(phase=phase, run="ok", key=mismatched, rows={"p": phase}),
            run.LIMIT,
        )
    with pytest.raises(ValueError, match="Different outcomes"):
        run.both(tmp_path, mismatched, "ok")


def test_method_and_duration_limits():
    for method, n in (("every4", 1), ("every2", 2)):
        with pytest.raises(ValueError):
            solver.drive(None, None, method, n)
        with pytest.raises(ValueError):
            a.check(None, {}, None, 2.0, method, n)


def test_same_startup_prefix():
    x = dict(initial=[0], startup={"reading": 1}, boundary=[672], later=[])
    assert solver.equality(x, dict(x, later=["new"]))
    assert not solver.equality(x, dict(x, boundary=[1]))
    assert solver.equality(None, None) and not solver.equality(x, None)
    assert not solver.equality(x, dict(intervals=[]))


@pytest.mark.parametrize("stage", a.STAGES)
def test_archive(stage):
    path = run.OUTPUTS[stage]
    if not path.exists():
        pytest.skip("Awaiting the public drive archive")
    archive = path.with_suffix(".json.gz")
    doc = json.loads(path.read_bytes())
    payload = run.store.read(archive, run.ARCHIVE)
    assert doc["protocol"] == a.PIN and doc["archive"] == digest(archive)
    assert doc["payload"] == run.fingerprint(payload)
    assert doc["runner"] == digest(run.Path(run.__file__))
    assert doc["solver"] == digest(run.Path(solver.__file__))
    assert doc["scoring"] == digest(run.Path(a.__file__))
    order = a.layout(stage, None if stage == "calibrate" else doc["selection"])
    if stage == "confirm":
        from scripts.workshop import drive_confirmation as followup
        from scripts.workshop import drive_verified as verified

        assert doc["raw_run"] == verified.CACHE
        assert doc["prefix_proof"] == digest(verified.short.OUT) == verified.PREFIX_SHA256
        assert doc["prefix_verifier"] == digest(run.Path(verified.__file__))
        assert doc["prefix_replay"] == digest(run.Path(verified.short.__file__))
        assert doc["confirmation"] == digest(run.Path(followup.__file__))
        assert doc["balance"] == digest(run.Path(followup.balance.__file__))
        first = run.OUTPUTS["calibrate"]
        assert doc["selection_sha256"] == digest(first)
        assert doc["selection"] == json.loads(first.read_bytes())["selection"]
        assert doc["matched"] == 64
    count = 0
    for key, item in zip(order, payload, strict=True):
        assert list(key) == item["key"]
        assert set(item["rows"]) == set(a.DIRECTIONS)
        assert isinstance(solver.inspect(item["release"])[2]["rejected"], list)
        for row in item["rows"].values():
            count += 1
            if not row or "intervals" in row:
                continue
            head = row["startup"]
            assert row["commands"] == a.control.applied(
                head, row["later"], 0.005 if key[3] == "5fs" else 0.00125
            )
            if key[1] != "step":
                a.control.sparse.scheduled("every2", None, head["travel"])
                changed = deepcopy(head["travel"])
                changed[0][2] = 0.0
                with pytest.raises(ValueError):
                    a.control.sparse.scheduled("every2", None, changed)
    assert count == doc["attempts"] == a.CASES[a.STAGES.index(stage)]
