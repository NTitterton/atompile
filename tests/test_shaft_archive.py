"""Check physical requests, typed exports and command reconstruction."""

import json
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pytest
from test_shaft_trials import MOMENT, key, settings
from test_torque import pair
from test_torque_rise_run import native

from nanollm.workshop import shaft_archive as data

m = data.api


def test_shaft_sources_and_types():
    assert len(data.sources()) == 6
    assert len(data.MODULES) == len(set(data.MODULES)) >= 10
    assert data.START.field("placement").type == pa.int16()
    for schema in (data.TRIAL, data.INTERVAL):
        assert schema.field("steps").type == pa.int32()
        assert pa.array([3 * 537600], type=schema.field("steps").type).to_pylist() == [1612800]
    assert data.SIGNAL.field("gain").type == pa.list_(pa.float64())
    assert data.INTERVAL.field("measured").type == pa.bool_()
    assert data.MATCH.field("primary").type == pa.bool_()
    assert sum(m.NUM.values()) == 3520 and sum(m.SIZES["intervals"].values()) == 5568
    for k in ("passed", "credit_eV", "status", "release_json", "signal", "rank"):
        assert k not in data.START.names
    with pytest.raises(ValueError):
        data.table([{"id": 1}], data.TRIAL)


@native
def test_short_native_roundtrip():
    src = settings()
    setup = m.setting(21, key(), None, src, MOMENT)
    # Keep the registered input physics but use the small unit-test rotor.
    mesh = pair()
    x = mesh.contacts(mesh.poses(0, 5.002, 81.5, -5.75)).tolist()
    release = dict(angle=0.002, field=x, error=None)
    row = data.solver.solve(mesh, src, m.seat(release), "every2", 1)
    trial, signal, slots, grade = m.separate(setup, release, row, MOMENT)

    def single(r, schema):
        return data.table([r], schema).to_pylist()[0]

    assert single(setup, data.START) == setup
    assert single(slots[0], data.INTERVAL) == slots[0] and slots[0]["measured"]
    tr = single(trial, data.TRIAL)
    sig = single(signal, data.SIGNAL)
    assert not grade["ok"] and m.recover(tr, sig) == (release, row)
    edited = deepcopy(sig)
    edited["gain"].pop()
    with pytest.raises(ValueError):
        m.recover(tr, edited)
    edited = deepcopy(sig)
    edited["forward_rad"][0] += 1.0
    with pytest.raises(ValueError):
        m.separate(setup, *m.recover(tr, edited), MOMENT)


def test_public_tables_if_present():
    if not data.PROOF.exists():
        pytest.skip("Await the verified Shaft Trials release")
    from atompile.fetch import digest

    proof = json.loads(data.PROOF.read_bytes())
    meta = json.loads(data.RECEIPT.read_bytes())
    assert meta["sha256"] == proof["dataset"]
    assert proof["counts"] == meta["counts"] == m.SIZES
    assert meta["card"] == digest(data.CARD)
    for k, v in data.details().items():
        assert v == proof[k] == meta[k]
    for split in m.SPLIT:
        assert proof["replay"][split]["attempts"] == m.NUM[split]
    assert (
        proof["decision"] == json.loads(Path("reports/common-drive.json").read_bytes())["decision"]
    )
    if data.FOLDER.is_dir():
        db = m.evidence(data.FOLDER, sha256=proof["dataset"])
        assert all(proof[k] == v for k, v in m.replay(db).items())
