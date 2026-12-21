import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanollm.catalog import catalog
from nanollm.dataset import DATA_SCHEMA, TRACE_NAMES, row
from nanollm.generate import identity, read_cache
from nanollm.lammps import PROBES, SAMPLES, tables
from nanollm.prompts import brief_json, decode_request
from nanollm.reference import check_xyz, parse_mmp

MMP = b"""mol (rim) def
atom 1 (6) (0, 0, 0) def
atom 2 (1) (1090, 0, 0) def
bond1 1
atomset (clamp) (0, 0, 0) 1 2
end1
group (Clipboard)
atom 3 (1) (1100, 0, 0) def
end
"""


def test_read_mmp():
    record = parse_mmp(MMP, "unit.mmp")
    assert record["n_atoms"] == 2 and record["clipboard_sites_skipped"] == 1
    assert record["bond_index"] == [(0, 1)]
    assert record["set_indices"] == [[0, 1]]
    assert record["chunk_names"] == ["rim"]
    check_xyz(record, b"2\nexample\nC 0 0 0\nH 1.09 0 0\n")
    with pytest.raises(ValueError):
        check_xyz(record, b"2\nexample\nC 0 0 0\nH 1090 0 0\n")
    assert record["id"] == parse_mmp(MMP, "copy.mmp")["id"]
    altered = parse_mmp(MMP.replace(b"2 (1)", b"2 (0)"), "fixture")
    assert altered["n_placeholders"] == 1 and altered["n_atoms"] == 1
    with pytest.raises(ValueError):
        parse_mmp(MMP.replace(b"bond1 1", b"bond1 9"), "broken.mmp")


def test_cache_and_parquet(tmp_path):
    b = next(catalog("train"))
    x = np.random.default_rng(2).normal(size=(len(PROBES), SAMPLES, 5))
    path = tmp_path / f"{b.key}.npz"
    np.savez(path, identity=identity(b), scan=x)
    y = read_cache(tmp_path, b)
    pq.write_table(
        pa.Table.from_pylist([row(b, y)], schema=DATA_SCHEMA), tmp_path / "sample.parquet"
    )
    reco = pq.read_table(tmp_path / "sample.parquet").to_pylist()[0]
    assert reco["id"] == b.key
    assert np.array_equal(x, np.stack([reco[k] for k in TRACE_NAMES], axis=-1))
    np.savez(path, identity="stale", scan=x)
    with pytest.raises(ValueError):
        read_cache(tmp_path, b)
    x[0, 0, 0] = np.nan
    np.savez(path, identity=identity(b), scan=x)
    with pytest.raises(ValueError):
        read_cache(tmp_path, b)


def test_parser_rejects_nonfinite_and_failed_runs():
    with pytest.raises(ValueError):
        tables("ERROR: failure")
    with pytest.raises(ValueError):
        tables("Step PotEng\n 0 nan\nLoop time\n")
    assert len(tables("Step PotEng\n 0 0.1\nLoop time\n")) == 1


def test_malformed_model_output_cannot_run_code():
    assert decode_request(brief_json("A8x17", 4, "light"))["load_nn"] == 4
    for message in [
        "run 100",
        "{}",
        brief_json("A8x17", True, "light"),
        brief_json("A8x17", 9, "light"),
        brief_json("A8x17", float("inf"), "light"),
        brief_json("A8x17", 3, "freeform"),
    ]:
        with pytest.raises(ValueError):
            decode_request(message)
