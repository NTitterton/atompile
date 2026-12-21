"""The bearing viewer and the data release must use a measured atomic trajectory."""

import numpy as np
import pyarrow.parquet as pq
import pytest

from atompile import drift_frames as frames
from nanollm.geometry import Bearing


def test_sampling_identities_and_nested_arrow_roundtrip(tmp_path):
    sample = dict(bearing="A8x17_Z22x5_0", policies=["supervised"], seed=48781, result_sha256="x")
    g = frames.graph(sample)
    b = Bearing.parse(g["bearing"])
    size = sum(map(len, b.parts()))
    assert (g["shaft_count"], size) == (304, 568)
    assert min(g["fixed_indices"]) >= 304
    assert len(g["atomic_numbers"]) == size
    x = np.random.default_rng(31).normal(size=(6, size, 3, 3))
    t = frames.block(g, x)
    dest = tmp_path / "samples.parquet"
    pq.write_table(t, dest, row_group_size=2, compression="zstd")
    new = pq.ParquetFile(dest).read()
    assert new.schema.equals(frames.FRAME_SCHEMA)
    np.testing.assert_array_equal(x, frames.arrays(new))
    with pytest.raises(ValueError):
        frames.inspect_frame_table(dest, g)


def test_raw_dump_parser(tmp_path):
    g = dict(atomic_numbers=[6, 1])
    rows = (
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS ff ff ff\n"
        "-1 1\n-1 1\n-1 1\n"
        + frames.HEADER
        + "\n1 1 1 2 3 4 5 6 7 8 9\n2 2 10 11 12 13 14 15 16 17 18\n"
    )
    file = tmp_path / "atoms.dump"
    file.write_text(rows)
    v = frames.read_dump(file, g, count=1)
    np.testing.assert_array_equal(v[0, 1, 1], [13, 14, 15])
    for source in [
        rows.replace("2 2 10", "2 1 10"),
        rows.replace("1 1 1 2", "2 1 1 2"),
        rows.replace("ff ff ff", "pp ff ff"),
        rows + rows,
    ]:
        file.write_text(source)
        with pytest.raises(ValueError):
            frames.read_dump(file, g, count=1)


def test_drift_angular_momentum_and_constraints():
    g = dict(shaft_count=2, atomic_numbers=[6, 6, 6], fixed_indices=[2])
    d = np.zeros((frames.N, 3, 3, 3))
    d[:, 0, 0, 0] = 1
    d[:, 1, 0, 0] = -1
    d[:, 0, 1, 1] = 0.5
    d[:, 1, 1, 1] = -0.5
    n = 6401
    r = dict(
        shaft_center_angstrom=np.zeros((n, 3)),
        izz_amu_a2=[24.022] * n,
        lz_amu_a2_per_ps=[12.011] * n,
        final_xyz_angstrom=d[0, :, 0].copy(),
    )
    assert max(frames.compare(g, r, d).values()) < 1e-9
    for at in [(2, 2, 1, 1), (3, 1, 1, 1), (0, 0, 0, 2), (42, 0, 2, 0), (-1, 0, 0, 0)]:
        broken = d.copy()
        broken[at] = np.nan if at[2] == 2 else 7.0
        with pytest.raises(ValueError):
            frames.compare(g, r, broken)


def test_offline_coordinate_codec_round_trip():
    import base64

    from atompile import drift_view
    from atompile.cli import parser

    coords = np.random.default_rng(93).normal(0, 0.2, (17, 5, 3))
    coords[0, 0] = [-0.5, 0.5, 7.0]
    coords[1, 0] = [0.0, 0.0, -62.0]
    coords[2, 0] = [63.0, -63.0, 63.0]
    v = base64.b64decode(drift_view.compact(coords))
    delta = []
    it = iter(v)
    for c in it:
        if c == 128:
            n = int.from_bytes(bytes([next(it), next(it)]), "little", signed=True)
        else:
            n = c if c < 128 else c - 256
        delta.append(n)
    xyz = np.array(delta).reshape(coords.shape).cumsum(0) / drift_view.PRECISION
    np.testing.assert_allclose(coords, xyz, rtol=0, atol=0.5 / drift_view.PRECISION)
    with pytest.raises(ValueError):
        drift_view.compact(np.full_like(coords, 64.0))
    args = parser().parse_args(["drift", "my-snapshot", "bearing.html"])
    assert args.output.name == "bearing.html" and args.command == "drift"
