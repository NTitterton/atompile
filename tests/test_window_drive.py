"""Keep the original identities and replay every grade after moving the shafts."""

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import mount_window as m
from scripts.workshop import mount_window as cli


@pytest.fixture(scope="module")
def inputs():
    path = Path(os.environ.get("ATOMPILE_SPLIT_TOLERANCE", cli.reference.DEFAULT))
    if not (path / "manifest.json").is_file():
        pytest.skip("Download Split Tolerance to replay the original inputs")
    return cli.reference.load_archive(path, m.MANIFEST)


def test_inputs_are_restricted(inputs):
    _, starts, _, _, _ = inputs
    for k in m.TRIES:
        w, a, j, d, t = k
        src = starts[m.template(k)]
        request = m.setup(src, k)
        earlier = json.loads(src["settings_json"])
        assert earlier["span_angstrom"] == 80.50
        assert request == dict(
            earlier,
            span_angstrom=a,
            dt_ps=m.prior.DT[t],
            requested_steps=round(672 / m.prior.DT[t]),
        )
        assert request["torque_pn_nm"] == (535 if d == "cold_forward" else -535)
    with pytest.raises(ValueError):
        m.setup(dict(src, span_A=80.25), k)
    with pytest.raises(ValueError):
        m.setup(dict(src, direction="cold_forward"), k)


def test_failed_seating_is_counted(inputs):
    k = m.TRIES[0]
    start = inputs[1][m.template(k)]
    data = dict(
        source_id=start["id"],
        settings=m.setup(start, k),
        release=dict(angle=None, field=None, error="No initial collision-free mesh"),
        raw=None,
    )
    v = cli.audit(inputs, k, data)
    assert not v["ok"] and v["work_eV"] == 0.0 and v["steps"] == 0
    assert v["first_failure"] == 0 and v["failed"] == [["unseated"]]
    with pytest.raises(ValueError):
        cli.audit(inputs, k, dict(data, raw={}))
    with pytest.raises(ValueError):
        cli.audit(inputs, k, dict(data, source_id="other"))
    other = deepcopy(data)
    other["settings"]["span_angstrom"] = 80.5
    with pytest.raises(ValueError):
        cli.audit(inputs, k, other)


def test_reject_extra_file(tmp_path):
    path = cli.directory(tmp_path, "measure")
    (path / "wrong").write_text("extra")
    with pytest.raises(ValueError):
        cli.directory(tmp_path, "measure")
    with pytest.raises(FileNotFoundError):
        cli.directory(tmp_path, "repeat", complete=True)
    cli.directory(tmp_path, "repeat")
    with pytest.raises(ValueError, match="Unexpected measurement inventory"):
        cli.directory(tmp_path, "repeat", complete=True)


def test_extend_previous(inputs):
    if not m.prior.OUT.exists():
        pytest.skip("Waiting for the 0.625 fs comparison")
    prev = json.loads(m.prior.OUT.read_bytes())
    meta = cli.reference.header(prev["build"])
    old = cli.load_previous(inputs, m.digest(m.prior.OUT), meta)
    assert set(old) == set(m.REFERENCE)
    assert len(old) == 576
    for k, v in inputs[2].items():
        w, a, j, s, t = k
        assert old[w, m.KNOWN[a], j, s, t] == v


def test_full_archive(inputs):
    if not m.OUT.exists():
        pytest.skip("Awaiting the four new shaft spacings")
    record = json.loads(m.OUT.read_bytes())
    assert m.digest(m.RAW) == record["archive"]
    raw = cli.io.store.read(m.RAW, cli.TOTAL)
    assert len(raw) == 768
    meta = cli.header(record["earlier"]["build"])
    checked = cli.grade(inputs, meta, raw, m.digest(m.prior.OUT))
    assert cli.encode(checked | dict(archive=record["archive"])) == cli.encode(record)
    for k in (0, 1, -1):
        row = raw[k]
        changed = list(row["case"])
        changed[1] = 80.375 if changed[1] == 80.0 else 80.0
        with pytest.raises(ValueError):
            cli.audit(inputs, tuple(changed), row["launch"])
