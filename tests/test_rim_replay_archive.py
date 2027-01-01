"""Trace model outputs by drawing and keep the blind table independent."""

from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.workshop import rim_replay_archive as b

m = b.m


def test_every_previous_source_is_pinned():
    paths = b.sources()
    assert set(paths) == {v + ".json" for v in m.PLANS.values()} | {
        "catalog.json",
        "objects.csv",
        "Diamond_Machine_Parts.LICENSE",
    }
    for k, v in m.FIXED.items():
        assert digest(paths[m.PLANS[k] + ".json"]) == v
    assert Path("artifacts/experiments/rim-replays") == b.FOLDER
    assert len(b.RAW) == 6


def test_blind_material_has_no_actions_and_answers_are_ordered():
    rows = m.e.material(m.e.locked(m.FIXED["draw"]))
    table = b.g.table(rows, b.PROBLEM)
    assert table.column_names == ["index", "factor", "offset", "initial", "sites"]
    assert table.to_pylist() == rows
    assert set(("before", "visible", "answer", "after", "coarse_credit", "change")) <= set(
        b.TURN.names
    )
    assert set(b.SCORE.names).isdisjoint(table.column_names[1:])
    assert b.PROMPT.field("markers").type.list_size == 16


def test_all_network_scores_survive_arrow_in_their_original_contexts():
    order = m.votes
    values = {
        k: np.asarray(np.random.default_rng(i + 170).standard_normal((120, 32)), dtype=np.float32)
        for i, k in enumerate(order.DESIGNERS)
    }
    # Keep matrix order visible across turn and network boundaries.
    raw = {}
    for j, who in order.groups(False):
        values["base"][0, 0] = len(raw)
        raw[order.key(j, who)] = order.pack(values)
    table = b.tables.bounded(m.logits(raw), b.LOGIT)
    assert len(table) == 43200 and table.schema == b.LOGIT
    restored = m.unpack(row for block in table.to_batches(256) for row in block.to_pylist())
    assert restored == raw
    with pytest.raises(ValueError):
        m.unpack(table.slice(1, 2).to_pylist())
