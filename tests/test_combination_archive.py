"""Round-trip feedback, 512 angular positions and large integer diagnostics."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from nanollm.workshop import combination_archive as archive

t = archive.api
c, q = t.c, t.q


class Store:
    def __init__(self, grids, observations):
        self.data = {
            "panels": grids,
            "games": observations,
            "excluded": pa.table(
                {"code": pa.array(sorted(archive.b.t.excluded()), type=pa.int64())}
            ),
        }

    def batches(self, name, part, *, offset=0, take=None, **kw):
        return self.data[name].slice(offset, take).to_batches(max_chunksize=115)


@pytest.fixture(scope="module")
def sample():
    scopes = ((0, 15),) + ((),) * 255
    arr = np.full((16 + 255, 36), 96, dtype="<i4")
    arr[1, 0] = c.MIN
    arr[2] = 34
    tables = (archive.f.Table(scopes, arr), archive.f.Table(scopes, np.full_like(arr, 19)))
    probes = archive.f.observations(tables, "0" * 16)
    tab = pa.concat_tables([archive.phase_table(k, pan) for k, pan in enumerate(tables)])
    games = archive.questions("test", probes * 32)
    return tables, probes, tab, games


def test_select_installation(sample):
    tables, probes, tab, games = sample
    store = Store(tab, games)
    match = t.Match.read(store, "test", 0)
    assert match.verify() == 15
    for i, (a, b) in enumerate(zip(tables, match.readings, strict=True)):
        assert a.pack() == b.pack()
        raw = b.pack()
        note = dict(size=len(raw), index=i, sha256=hashlib.sha256(raw).hexdigest())
        assert t.verify(0, i, b, note) == a.ticks.size
        with pytest.raises(ValueError, match="phase"):
            t.verify(0, 1 - i, b, note)
    assert [x.pack() for x in match.prompts] == [x.pack() for x in probes]
    assert len(list(t.questions(store, "test"))) == 480
    with pytest.raises(ValueError, match="Missing phase"):
        t.Match.read(Store(tab.slice(0, 511), games), "test", 0)
    with pytest.raises(ValueError, match="order"):
        t.Match.read(Store(tab.slice(256), games), "test", 0)
    with pytest.raises(ValueError, match="observations"):
        archive.questions("test", probes)


def test_later_installation_in_multiple_batches(sample):
    tables, _, first, games = sample
    last = pa.concat_tables([archive.phase_table(62 + k, v) for k, v in enumerate(tables)])
    frames = pa.concat_tables([first] * 31 + [last])
    restored = t.Match.read(Store(frames, games), "test", 31)
    assert [v.pack() for v in restored.readings] == [v.pack() for v in tables]
    assert restored.verify() == 15


def test_shared_panel_schema(sample):
    _, _, tab, _ = sample
    panel = c.Panel("train", ((),) * 256, np.full((256, 38), 435, dtype="<i4"))
    train = archive.phase_table(0, panel, "train")
    assert train.schema == tab.schema
    assert train["phase"].to_pylist() == [0] * 256
    probes = archive.b.observations("train", archive.digest(archive.b.REPORT))
    games = archive.questions("train", probes)
    assert t.Match.read(Store(train, games), "train", 0).readings[0].pack() == panel.pack()
    with pytest.raises(ValueError, match="load grid"):
        archive.phase_table(0, panel)
    with pytest.raises(ValueError, match="angle measurements"):
        list(t.phases(Store(tab, games), 0, "train"))
    with pytest.raises(ValueError, match="order"):
        list(t.phases(Store(tab.slice(256), games), 0, "train"))


def test_results_can_be_replayed(sample, monkeypatch):
    tables, probes, _, _ = sample
    monkeypatch.setattr(t.act, "N", len(probes))
    menu = {
        k: [q.candidates(probe, set()).get(k, probe.draft) for probe in probes]
        for k in t.act.ENTRIES
    }
    data = t.scores.at_site(0, tables, menu, probes, set())
    encoded = archive.scored(data, probes, set())
    assert len(encoded) == 15 * 28
    rows = encoded.to_pylist()
    assert list(t.outcomes(rows, probes, set())) == data
    rows[0]["unclipped"][3] = "007"
    with pytest.raises(ValueError, match="raw squares"):
        list(t.outcomes(rows, probes, set()))
    rows = encoded.to_pylist()
    rows[-1]["skipped"] = None
    with pytest.raises(ValueError, match="target record"):
        list(t.outcomes(rows, probes, set()))


def test_training_observations():
    observations = archive.b.observations("train", archive.digest(archive.b.REPORT))
    games = archive.questions("train", observations)
    assert len(games) == 1024
    assert games.schema.field("costs").type.list_size == 49
    assert sum(t.COUNTS["decisions"].values()) == 12480
    assert t.COUNTS["outcomes"]["test"] == 13440
    assert t.COUNTS["panels"] == dict(train=16384, test=16384)
    assert archive.sources()["results.json"] == archive.grade.REPORT
    assert len(set(archive.sources().values())) == len(archive.sources())


def test_receipt_after_review():
    if not archive.PROOF.exists():
        pytest.skip("Tooth Combinations archive not measured yet")
    proof = archive.b.sweep.verify_file(archive.PROOF, archive.digest(archive.PROOF))
    package = archive.b.sweep.verify_file(archive.RECEIPT, archive.digest(archive.RECEIPT))
    assert proof["dataset"] == package["sha256"]
    for k, v in archive.details().items():
        assert package[k] == proof[k] == v
    assert proof["verified"]["training"] == 38016416
    assert proof["verified"]["probes"] == 49 * (1024 + 480)
    assert proof["comparisons"] == 13440
    assert proof["logits"] == 2 * t.act.N * sum(t.p.width(k) for k in t.p.PLAYERS)
    assert all(Path(f).is_file() for f in archive.sources().values())
