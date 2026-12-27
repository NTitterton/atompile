"""Pair exact installations rather than independent atomic predictions."""

from types import SimpleNamespace

import numpy as np
import pytest

from nanollm.bevel import force_stats as fs
from nanollm.bevel import forcecheck as fc


def test_vector_cancellation():
    mask = fc.output()
    j = np.nonzero(mask)[0][0]
    k = np.nonzero(~mask)[0][0]
    z = np.zeros((4, len(mask), 3), np.float32)
    z[:2, j, 0] = 1
    z[2:, j, 0] = -1
    z[:, k, 1] = 8
    new = fs.vectors(z, z[0])
    assert new[1].tolist() == [0, 0, 0]
    assert np.all(fs.magnitudes(new[2:6]) == fc.NN)
    assert np.allclose(fs.magnitudes(new[6:]), fc.NN / 3.0)
    assert fs.cosine(new[0], new[1]) is None
    assert fs.cosine(new[2], new[5]) == pytest.approx(-1.0)


def test_free_atoms_and_force_resultant():
    free = np.nonzero(~fs.elastic.restraints("anchors"))[0]
    fixed = np.nonzero(fs.elastic.restraints("anchors") & fc.output())[0]
    f = np.zeros((4, 10092, 3), dtype=np.float32)
    f[:, fixed[0], 0] = 10.0
    f[:, free[12], 2] = 1.0
    e = np.zeros(4)
    q = f[:, :, 0]
    meta = dict(
        state_id="one",
        case=0,
        direction=1,
        source_design=1280,
        design=1858,
        support="anchors",
        peak=0,
        array_sha256="test",
    )
    row = fs.state(SimpleNamespace(info=meta, forces=f[0]), e, f, q)
    assert row["peak_free_id"] == [free[12]] * 6
    assert row["norm_nn"][0] >= 10 * fc.NN
    assert row["free_rms_ev_a"] == pytest.approx([1 / np.sqrt(9110)] * 6)
    assert row["peak_charge_id"] == [fixed[0]] * 4
    assert row["member_rms_spread_nn"] == 0.0
    assert row["free_rms_difference_ev_a"] == [0.0] * 6
    assert fs.diagnostics([row])["any_members_opposing"] == 0


def synthetic():
    entries = []
    for k in range(32):
        for mode in ("rigid", "anchors"):
            for sign in (-1, 1):
                for source in (1280, 1858):
                    for design in (1280, 1858):
                        if k in (9, 20) and source == 1280 and design == 1858 and sign == 1:
                            continue
                        state = dict(
                            support=mode,
                            case=k,
                            direction=sign,
                            source_design=source,
                            design=design,
                            peak=source,
                        )
                        value = 10 + (design == 1858) + 2 * (source == 1858) + k + sign
                        entries.append(dict(state=state, norm_nn=[value]))
    return entries


def test_contrast_pairing_and_exclusions():
    cfg = fc.settings()
    source = cfg["source"]
    data, omissions = fs.index(synthetic(), source)
    assert len(omissions) == 4 and len(data) == 508
    pairs = fs.panels(data, "anchors", "matched", source, 0)
    own = fs.panels(data, "anchors", "own", source, 0)
    assert set(pairs) == set(range(32)) - {9, 20}
    assert len(own) == 32
    a, b = (fs.paired(p, cfg["analysis"]) for p in (pairs, own))
    assert a["pose_pairs"] == 4 and a["interval"] == [1.0, 1.0]
    assert b["pose_pairs"] == 2 and b["interval"] == [3.0, 3.0]
    data["anchors", 0, 1, 1280, 1858]["state"]["peak"] = 1858
    with pytest.raises(ValueError, match="different angles"):
        fs.panels(data, "anchors", "matched", source, 0)


def test_swapping_or_dropping_a_record_is_detected():
    rows = synthetic()
    for bad in (rows[1:], rows + [rows[0]]):
        with pytest.raises(ValueError):
            fs.index(bad, fc.settings()["source"])


def test_resampling_keeps_the_four_inseparable():
    # The poses swing widely within each installation, but the paired
    # difference averaged over a complete installation is always zero.
    groups = {0: [[0, 10], [20, 0], [0, 20], [10, 0]], 1: [[10, 20], [10, 0], [0, 40], [40, 0]]}
    assert fs.paired(groups, fc.settings()["analysis"])["interval"] == [0.0, 0.0]
