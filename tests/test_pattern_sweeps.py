"""Integrity of raw independent measurements and strict controls for repeated reads."""

import numpy as np
import pytest

from nanollm.workshop import pattern_sweeps as g


def test_raw_payload(tmp_path):
    x = np.zeros((256, 2), dtype="<i4")
    rec = g.c.Panel("pilot", ((),) * 256, x)
    path = g.file(tmp_path, 0)
    path.write_bytes(rec.pack())
    assert np.array_equal(g.load_raw("pilot", path).ticks, x)
    link = tmp_path / "example.bin"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        g.load_raw("pilot", link)
    with pytest.raises(ValueError):
        g.load_raw("train", path)


def test_fixed_log(tmp_path):
    p = tmp_path / "notes.json"
    d = {"size": 512}
    g.record(p, d, False)
    g.record(p, d, True)
    assert g.verify_file(p, g.digest(p)) == d
    with pytest.raises(ValueError):
        g.record(p, d, False)
    with pytest.raises(ValueError):
        g.record(p, {}, True)
    with pytest.raises(ValueError):
        g.verify_file(p, "1" * 64)


def test_refuse_missing_control():
    with pytest.raises(ValueError, match="sealed"):
        g.processed("train", None, None)
    with pytest.raises(ValueError, match="sealed"):
        g.processed("test", None, None)
