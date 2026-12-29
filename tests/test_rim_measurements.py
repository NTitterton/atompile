"""Portable representations must retain the complete original control trials."""

import pyarrow.parquet as pq
import pytest

from nanollm.workshop import rim_measurements as m


@pytest.fixture(scope="module")
def controls(tmp_path_factory):
    line = m.design.layouts()["size"]
    old = [dict(key=list(k), records=q) for k, q in m.size.previous().items()]
    rows = m.launches(old, line, "size")
    path = tmp_path_factory.mktemp("launch") / "old.parquet"
    pq.write_table(rows, path)
    out = pq.read_table(path, use_threads=False)
    assert rows.equals(out)
    return {r["id"]: r for r in line.to_pylist()}, old, out.to_pylist()


def test_previous(controls):
    line, old, rows = controls
    assert len(rows) == 256
    assert all(item["reused"] and not item["shared"] for item in rows)
    assert list(m.result.grouped(rows, "size", line, m.f.settings())) == old
    assert m.result.PHYSICAL == m.base.two.PHYSICAL
    assert tuple(m.EQUILIBRIA.names[4:]) == m.scan.FIELDS
    assert m.result.STOPS == m.scan.t.STOPS


@pytest.mark.parametrize(
    "name",
    [
        "load_pn_nm",
        "case",
        "drive",
        "span_angstrom",
        "clock",
        "steps",
        "requested_steps",
        "credit",
        "shared",
        "reused",
        "id",
        "dt_ps",
        "positive_work_ev",
        "within_budget_pass",
        "failures",
        "candidate",
    ],
)
def test_mislabeled_start(controls, name):
    line, _, rows = controls
    first = dict(rows[0])
    first[name] = "different"
    with pytest.raises(ValueError):
        list(m.result.grouped([first, *rows[1:8]], "size", line, m.f.settings()))


def test_position_must_be_unique(controls):
    line, _, rows = controls
    for data in (rows[:7], rows[:8] + rows[:8]):
        with pytest.raises(ValueError):
            list(m.result.grouped(data, "size", line, m.f.settings()))


def test_state_paths(tmp_path):
    old = m.reused()
    assert len(old) == 4
    n = "963.reference"
    with pytest.raises(FileNotFoundError):
        list(m.states(tmp_path, {n: old[n]["readings"]}))
    folder = tmp_path / "compliance-points"
    folder.mkdir()
    (folder / "reference.0.bin").write_bytes(b"zero")
    with pytest.raises(ValueError, match="state"):
        list(m.states(tmp_path, {n: old[n]["readings"]}))
