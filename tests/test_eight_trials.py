"""Test interrupted and reversed evaluations without requiring the field cache."""

import numpy as np
import pytest

from nanollm.workshop import eight_fields as s


def readings(mode, words, k=100):
    reading = s.score.Result(
        (5,) * 5, np.array([[k, 10, 9], [100, 12, 10]], dtype=np.int64), "0" * 64
    )
    return {w: {a: reading.pack() for a in s.rules.PANELS[mode]} for w in words}


@pytest.mark.parametrize("mode", ["fine", "coarse"])
def test_resume_before_reverse_and_extra_files(tmp_path, mode):
    words = [s.d.s.name(i) for i in range(s.SIZE[mode] + 1)]
    parts = s.batches(mode, words)
    assert len(parts) == 2 and len(parts[-1]) == 1
    job = dict(mode=mode)
    s.folder(tmp_path, mode, "measure", True)
    with pytest.raises(ValueError):
        s.complete(tmp_path, mode, "measure", parts)

    def run(w):
        return readings(mode, w)

    a = s.block(tmp_path, job, "measure", 0, parts[0], run)
    assert a == s.block(tmp_path, job, "measure", 0, parts[0], lambda w: pytest.fail())
    with pytest.raises(ValueError):
        s.block(tmp_path, {**job, "change": "x"}, "measure", 0, parts[0])
    second = s.folder(tmp_path, mode, "repeat", True)
    with pytest.raises(ValueError, match="Different"):
        s.block(tmp_path, job, "repeat", 0, parts[0], lambda w: readings(mode, w, 113))
    with pytest.raises(ValueError, match="Missing"):
        s.block(tmp_path, job, "repeat", 1, parts[1], run)
    s.block(tmp_path, job, "measure", 1, parts[1], run)
    for i in [1, 0]:
        s.block(tmp_path, job, "repeat", i, parts[i], run)
    assert s.collect(tmp_path, job, words) == readings(mode, words)
    (second / "extra").write_text("extra")
    with pytest.raises(ValueError):
        s.collect(tmp_path, job, words)


def test_calibration_must_be_identical():
    old = s.controls()
    assert len(old) == 6
    for mode, steps in s.rules.PANELS.items():
        rows = {w: {k: fields[k] for k in steps} for w, fields in old.items()}
        s.validate_control(mode, rows, old)
        with pytest.raises(ValueError):
            s.validate_control(mode, readings(mode, list(old)), old)
        with pytest.raises(ValueError):
            s.validate_control(mode, {}, old)


def test_bad_folders_and_batch_indices(tmp_path):
    for k in (-1, True, 1.5, 1000):
        with pytest.raises(ValueError):
            s.filename(k)
    for args in (("coarse", "wrong"), ("force", "measure")):
        with pytest.raises(ValueError):
            s.folder(tmp_path, *args, True)
    with pytest.raises(ValueError):
        s.batches("fine", [s.d.REFERENCE] * 2)
    (tmp_path / "coarse").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        s.folder(tmp_path, "coarse", "measure", True)
