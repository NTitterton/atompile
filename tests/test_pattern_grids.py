"""Keep the same tooth and load assignments at higher resolution."""

import numpy as np
import pytest

from atompile import pattern_grids as g


def example():
    designs = {k: ["2" * 16] * 480 for k in g.NAMES}
    values = np.ones((256, 36), dtype="<i4")
    values[:, 14:22] = np.arange(8)
    panel = g.c.Panel("test", ((),) * 256, values)
    coarse = values[:, 14:22]
    fine = np.full((512, 8), 9000, dtype="<i4")
    fine[1::2] = coarse
    return (
        designs,
        panel,
        [
            dict(**j, original=coarse.tolist(), refined=fine.tolist(), residual=1e-8)
            for j in g.jobs(designs)
        ],
    )


def test_recheck():
    designs, panel, rows = example()
    assert len(rows) == 32
    assert rows[0]["id"] == 7 and rows[-1]["id"] == 472
    assert rows[0]["loads"] == [887, -887, 912, -912, 937, -937, 962, -962]
    note = g.report(rows, designs, set(), lambda i: panel)
    assert note["unique"] == 8 and note["total"] == 65536
    for v in note["summary"].values():
        assert v["direct"] == v["local"] == v["same_angles"]
        assert v["added_angles"]["worst"] == 81
        assert v["dense"]["worst"] == pytest.approx((81 + 0.007**2) / 2)
    entry = g.check(rows[0], panel, {int("2" * 16, 4)})
    assert entry["dense"]["worst"] == pytest.approx(36_000_000 + (81 + 0.007**2) / 2)
    assert entry["added_angles"]["rms"] == 9


def test_direct_mismatch():
    designs, panel, rows = example()
    row = rows[0]
    row["original"][0][1] += 1
    assert g.check(row, panel, set())["match"]["changed"] == 1
    with pytest.raises(ValueError, match="repeated"):
        g.report(rows, designs, set(), lambda i: panel)
    for v in (3, g.c.MIN, g.c.MIN + 3):
        row["original"][0][1] = v
        with pytest.raises(ValueError, match="disagree"):
            g.check(row, panel, set())
    row["original"][0][1] = 1
    row["refined"][1][1] = g.c.MIN
    data = g.check(row, panel, set())
    assert data["refinement"]["lost"] == 1
    assert data["same_angles"]["missed"] == 1 and data["same_angles"]["rms"] is None
    assert data["dense"]["worst_action"] == 1
    row["residual"] = 2e-5
    with pytest.raises(ValueError, match="residual"):
        g.check(row, panel, set())


def test_controls():
    _, panel, rows = example()
    for value in (
        dict(id=5),
        dict(site=1),
        dict(name="base"),
        dict(loads=[]),
        dict(original=[[1] * 8]),
        dict(refined=np.ones((512, 8))),
    ):
        with pytest.raises(ValueError):
            g.check(rows[0] | value, panel, set())
