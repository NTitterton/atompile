"""Verify typed angular panels, source hashes and receipt agreement."""

import numpy as np
import pyarrow as pa
import pytest

from nanollm.workshop import fixed_archive as f

api = f.api


def test_commitments():
    note, info, labels = f.context()
    assert len(info["geometries"]) == 49
    assert sum(len(job["words"]) for job in info["jobs"]) == api.SIZES["test"]
    assert sum(len(team) for team in note["designs"].values()) == 45
    assert labels["readings"] == 19922944
    assert f.digest(f.INTERACTIONS) == f.FIRST


@pytest.mark.parametrize("part", ["train", "test"])
def test_complete_panel(part):
    words = sorted(api.WORDS)
    count = len(words) * len(api.LOADS[part]) * api.ANGLES[part]
    values = np.arange(count, dtype="<i4").reshape(len(words), api.ANGLES[part], -1)
    values[3, 1, 1] = api.c.MIN
    values[7, 3, 6] = -9_000_000
    job, a, rows = f.record(part, 3, words, 17, values)
    assert job["first_angle"] == 17 * api.ANGLES[part]
    assert len(rows) == 32 and rows[3]["missed"][1] == rows[7]["clipped"][6] == 1
    start = 117
    b = pa.concat_tables([a.slice(0, start), a.slice(start)])
    assert np.array_equal(api.unpack(b, part, job), values)
    assert not api.unpack(b, part, job).flags.writeable
    with pytest.raises(ValueError, match="tick stream"):
        api.unpack(b, part, dict(job, grid_sha256="f" * 64))
    with pytest.raises(ValueError):
        api.unpack(a.slice(0, len(a) - 1), part, job)
    with pytest.raises(ValueError):
        api.unpack(a.set_column(2, "turn64", pa.array([0] * len(a))), part, job)
    with pytest.raises(ValueError):
        api.unpack(a.set_column(1, "word", pa.array([words[-1]] * len(a))), part, job)
    with pytest.raises(ValueError):
        api.unpack(
            a.set_column(3, "ticks", pa.array([[0]] * len(a), type=pa.list_(pa.int32()))), part, job
        )
    with pytest.raises(ValueError):
        f.record(part, 0, words[::-1], 0, values)
    with pytest.raises(ValueError):
        f.record(part, 0, words, start, values[:, :-1])


@pytest.mark.skipif(not f.PROOF.exists(), reason="Waiting for Fixed Rim archive")
def test_results_and_provenance():
    def read(path):
        return f.study.sweep.verify_file(path, f.digest(path))

    receipt = read(f.RECEIPT)
    audit = read(f.PROOF)
    assert receipt["sha256"] == audit["dataset"]
    assert receipt["counts"] == audit["counts"] == api.COUNTS
    assert all(receipt[key] == audit[key] == value for key, value in f.details().items())
    assert audit["train"]["readings"] == 19_922_944
    assert audit["test"]["readings"] == 40_402_944
    assert audit["readings"] == 60_325_888
    assert audit["drawings"] == 49
    original = read(f.score.REPORT)
    assert audit["primary"] == original["primary"] and audit["secondary"] == original["secondary"]
