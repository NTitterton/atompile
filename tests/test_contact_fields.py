"""Static pose observations must have no dependency on a load or motion label."""

import hashlib
import importlib
import json
import math
import statistics as st
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from atompile.fetch import digest
from nanollm.gears import contact_fields as fields
from nanollm.gears import coordinate_inputs as coords
from nanollm.gears import turn_exam
from nanollm.gears.tournament import fingerprint
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM


def scalar(samples, ratio):
    def clip(v, scale):
        return v / (scale + abs(v))

    def rms(q):
        return math.sqrt(st.fmean(x * x for x in q))

    gap, energy, force, output, net = [], [], [], [], []
    for e, fx, fy, fz, a, b, _, r in samples.tolist():
        gap.append(min(r, 1.5))
        energy.append(clip(e, 1))
        force.append(clip(math.hypot(fx, fy, fz) * EV_PER_ANGSTROM_TO_NN, 8))
        output.append(clip(b * EV_TO_PN_NM, 810))
        net.append(clip((a - ratio * b) * EV_TO_PN_NM, 810))
    return [
        round(x * 1e6)
        for x in (
            min(gap),
            st.fmean(gap),
            st.fmean(r < 0.68 for r in gap),
            st.fmean(energy),
            st.pstdev(energy),
            st.fmean(force),
            max(force),
            st.fmean(output),
            st.pstdev(output),
            rms(net),
            max(map(abs, net)),
            rms([a - net[i - 1] for i, a in enumerate(net)]),
        )
    ]


def test_independent_reduction_and_relative_orientation():
    rng = np.random.default_rng(617)
    a = rng.normal(size=(2, 72, 5, 8))
    a[..., 6:] = np.abs(a[..., 6:])
    a[0, 0, 0, 7] = 0.68
    a[1, 0, 1, :6] = 1e12
    observed = fields.reduce(a, 0.5)
    assert observed.shape == (2, 60)
    for j, item in enumerate(a):
        assert observed[j].tolist() == [v for k in range(5) for v in scalar(item[:, k], 0.5)]
    assert np.array_equal(fields.reduce(np.roll(a, 5, axis=1), 0.5), observed)
    assert np.array_equal(fields.reduce(a[:, ::-1], 0.5), observed)
    assert not np.array_equal(fields.reduce(a[:, :, ::-1], 0.5), observed)
    a[..., 4] = a[..., 5] * 0.5
    assert not fields.reduce(a, 0.5).reshape(2, 5, 12)[:, :, 9:].any()
    for batch in (a[:, :19], a[:, :, :4], a[:, :, :, :6], a + np.nan):
        with pytest.raises(ValueError):
            fields.reduce(batch, 0.5)


@pytest.fixture
def release(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    s = importlib.import_module("field_summary")
    return s, s.check(s.DEST, s.REPORT)


def test_every_held_out_mount_matches_its_physical_address(release):
    _, grid = release
    rows = turn_exam.questions()
    queries = [coords.parse(r["prompt"]) for r in rows]
    ever = set()
    locations = list(fields.addresses())
    for q in queries:
        indices = fields.index(q)
        assert len(set(indices.tolist())) == 75
        ever.update(indices.tolist())
        pairs = [locations[i] for i in indices]
        assert {p[0] for p in pairs} == {q.mesh}
        assert np.allclose(np.asarray([p[1:] for p in pairs]), q.poses, rtol=0, atol=1e-12)
    assert len(ever) == 2277
    with pytest.raises(ValueError):
        fields.index(replace(queries[0], span=queries[0].span + 0.01))
    with pytest.raises(ValueError):
        fields.index(replace(queries[0], mesh="P6-S16"))
    q = queries[0]
    x = grid.inputs([q, replace(q, load=-q.load, pitch=18, support=100)], centroid=False)
    y = grid.inputs([q], centroid=True)
    assert x.dtype == np.float32 and np.array_equal(x[0], x[1])
    assert np.unique(x[0], axis=0).shape[0] > 5
    assert y.shape == (1, 75, 60) and (y == y[0, 0]).all()
    ref = grid.data[fields.PAIRS.index(q.mesh)].reshape(975, 60).mean(axis=0)
    assert np.array_equal(y[0, 0], (ref / 1e6).astype(np.float32))
    assert not grid.data.flags.writeable
    assert not grid.centers.flags.writeable


def test_grid_integrity_and_earlier_shards(release, tmp_path):
    s, g = release
    assert s.recipe()["inputs"]["measures"] == list(fields.MEASURES)
    with pytest.raises(ValueError, match="Unexpected"):
        fields.Fields.load(s.DEST, sha256="0" * 64)
    with pytest.raises(ValueError, match="magnitudes"):
        x = g.data.copy()
        x[0, 0, 0, 0, 0] = 2_000_000
        fields.Fields(x)
    path = tmp_path / "reordered.parquet"
    pq.write_table(g.table().take(np.arange(9750)[::-1]), path)
    with pytest.raises(ValueError, match="order"):
        fields.Fields.load(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if not (s.ROOT / "data/gear_fields/test/H16-S16-k0.parquet").exists():
        return
    snap = s.Snapshot(s.ROOT, sha256=s.recipe()["parent"])
    batch = next(snap.batches("gear_fields", "test", batch_size=13))
    (m, i, c), _, raw = s.consume(batch, "test")
    teeth = [int(k[1:]) for k in m.split("-")]
    actual = fields.reduce(raw, teeth[0] / teeth[1])
    assert np.array_equal(actual, g.data[fields.PAIRS.index(m), i, :, fields.CLOCKS.index(c)])
    assert scalar(raw[8, :, 0], teeth[0] / teeth[1]) == actual[8, :12].tolist()
    with pytest.raises(ValueError):
        s.consume(batch, "train")
    with pytest.raises(ValueError):
        s.consume(batch.slice(1), "test")


def test_every_rebuilt_contact_matches_the_released_table(release):
    source, grid = release
    receipt = json.loads(Path("reports/contact-rebuilt.json").read_bytes())
    assert receipt["table"] == digest(source.DEST)
    assert receipt["parent"] == digest(source.REPORT)
    assert receipt["script"] == digest(Path("scripts/field_cad.py"))
    assert receipt["exhaustive"] and receipt["changed"] == receipt["max_delta"] == 0
    pins = {k: receipt[k] for k in ("table", "parent", "kernel", "script", "source", "cad")}
    context = fingerprint(pins)
    assert context == receipt["context"]
    assert set(receipt["meshes"]) == set(fields.PAIRS)
    assert (receipt["rows"], receipt["poses"], receipt["scalars"]) == (9750, 8307000, 585000)
    for field in ("rows", "poses", "scalars", "changed"):
        assert sum(r[field] for r in receipt["meshes"].values()) == receipt[field]
    for i, key in enumerate(fields.PAIRS):
        expected = receipt["meshes"][key]
        hashes = []
        for x, y, j in np.ndindex(fields.SHAPE[1:]):
            values = grid.data[i, x, y, j].tolist()
            hashes.append(
                fingerprint(
                    dict(
                        context=context,
                        mesh=key,
                        span_id=x,
                        axial_id=y,
                        register_id=j,
                        millionths=values,
                    )
                )
            )
        assert len(hashes) == expected["rows"] == 975
        assert len(hashes) * fields.WIDTH == expected["scalars"]
        assert expected["sha256"] == fingerprint(hashes)
