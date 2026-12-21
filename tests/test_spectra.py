from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import spectra
from atompile.fetch import atomic_json, digest
from atompile.tasks import split_for


def test_unit_validation_and_missing_values():
    e = spectra.RESOLUTION
    table = pa.table(
        dict(
            homo_native=[[-1000 * e], None, [-1200 * e, -1234 * e]],
            lumo_native=[[300 * e], None, [50 * e, 250 * e]],
            gap_native=[[1300 * e], None, [1250 * e, 1484 * e]],
        )
    )
    sample, tally = spectra.values(table)
    assert tally == dict(missing=1, one_channel=1, two_channels=1, rows=3)
    assert spectra.quantization(sample)["outside_grid"] == 0
    sample[0, 0] += e * 0.3
    assert spectra.quantization(sample)["outside_grid"] == 1
    modified = table.set_column(2, "gap_native", pa.array([[1300 * e], None, [1250 * e, 999.0]]))
    with pytest.raises(ValueError, match="energies"):
        spectra.values(modified)
    modified = table.set_column(2, "gap_native", pa.array([[1300 * e], None, [1250 * e]]))
    with pytest.raises(ValueError, match="channels"):
        spectra.values(modified)


def test_paired_method_baseline_train_only(tmp_path):
    files = {}
    for split in ("train", "validation", "test"):
        group = next(g for i in range(1000) if split_for(g := str(i)) == split)
        error = 0.75 if split == "test" else 0.0
        table = pa.table(
            dict(
                split=[split] * 4,
                group=[group] * 4,
                pm6_gap_native=[[3.0], [4.0], [10.0], None],
                b3lyp_gap_native=[[1 + error], [3 + error], [40.0], [59.0]],
                multiplicity=[1, 1, 2, 1],
            )
        )
        key = Path(split) / "pairs.parquet"
        (tmp_path / split).mkdir()
        pq.write_table(table, tmp_path / key)
        files[str(key)] = {"sha256": digest(tmp_path / key)}
    atomic_json(tmp_path / "manifest.json", dict(files=files, counts={"accepted": 12}))
    result = spectra.calibration(tmp_path)
    assert np.isclose(result["fit"]["slope"], 2.0)
    assert np.isclose(result["fit"]["offset_ev"], -5.0)
    test = result["scores"]["test"]
    assert test["n"] == 2 and np.isclose(test["methods"]["linear"]["mae_ev"], 0.75)
    assert result["scores"]["validation"]["methods"]["linear"]["mae_ev"] < 1e-12
