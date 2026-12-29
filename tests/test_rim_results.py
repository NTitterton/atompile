"""Misindexed measurements can reverse an apparent advantage at fixed mass."""

import math

import pytest

from atompile import rim_results as r


def points():
    for grid in (16, 64):
        for j in range(grid * 16):
            for sign in (1, -1):
                gap = 0.61 if j == 0 and sign == 1 else 0.75
                err = 1 if j % 2 == 0 else -2
                yield dict(
                    body="shared",
                    per_pitch=grid,
                    index=j,
                    load_pN_nm=sign * 925,
                    reason="gap" if gap < 0.62 else None,
                    lag=0.03,
                    input_pN_nm=462.5 * sign + err,
                    ticks=err * 1000,
                    gap=gap,
                    support_nN=4.0,
                    imbalance_pN_nm=0.0,
                )


def test_signed_subsampling():
    data = list(points())
    grid = r.curves(iter(data), ["shared"])["shared"]
    assert {k: v["total"] for k, v in grid.items()} == {"16": 512, "32": 1024, "64": 2048}
    assert grid["32"]["rms_pN_nm"] == 1
    assert grid["32"]["stops"] == {"gap": 1}
    assert grid["64"]["signed"] == [
        dict(misses=1, loss=2559_000000),
        dict(misses=0, loss=2560_000000),
    ]
    assert grid["16"]["rms_pN_nm"] == pytest.approx(math.sqrt((256 * 5 - 1) / 511))
    first = data[0]
    first.update(
        reason="no seat",
        lag=None,
        input_pN_nm=None,
        ticks=None,
        gap=None,
        support_nN=None,
        imbalance_pN_nm=None,
    )
    assert r.curves(data, ["shared"])["shared"]["16"]["stops"] == {"no seat": 1}
    with pytest.raises(ValueError, match="Extra"):
        r.curves(data + data[:1], ["shared"])
    with pytest.raises(ValueError, match="Missing"):
        r.curves(data[:-1], ["shared"])


@pytest.mark.parametrize(
    "bad",
    [
        dict(reason="unstable"),
        dict(input_pN_nm=462.5 - 1),
        dict(load_pN_nm=-925),
        dict(index=2),
        dict(support_nN=math.nan),
        dict(reason=None),
        dict(reason="phase"),
        dict(ticks=True),
        dict(imbalance_pN_nm=0.03),
        dict(lag=-0.36),
        dict(reason="unknown"),
    ],
)
def test_bad_poses(bad):
    first = next(points())
    with pytest.raises(ValueError):
        r.curves([dict(first, **bad)], ["shared"])


def test_shared_pairs_have_both_panels_and_no_copies():
    full, program = [], []
    for grid in r.tooth_motion.PANELS:
        for j in range(16):
            v = list(range(j, j + 8))
            if j < 8:
                full.append(
                    dict(key=[grid, "963." + r.gear_rims.BODY, "fixed", j], records=v.copy())
                )
            program.append(dict(key=[grid, j, r.gear_rims.REFERENCE], records=v))
    assert r.overlap(full, reversed(program)) == 128
    for records in (full[:-1], full + full[:1]):
        with pytest.raises(ValueError):
            r.overlap(records, program)
    program[1]["records"][3] = 9
    with pytest.raises(ValueError, match="Different"):
        r.overlap(full, program)
