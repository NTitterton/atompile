"""Interactions, paired uncertainty and energy on overlapping passes."""

import numpy as np
import pytest

from nanollm.rival import results
from nanollm.workshop import mounting_changes as study
from nanollm.workshop import mounting_effects as scores


def test_paired_weights():
    cfg = dict(resamples=300, seed=71)
    samples = results.draw(19, cfg)
    weights = scores.weights(19, cfg)
    z = np.arange(19, dtype=float) ** 2
    np.testing.assert_allclose(z[samples].mean(1), weights @ z / len(z))


def test_order_invariant_effects_and_reversal():
    # Interaction requiring two changes is shared half each. Three-way effect is split in thirds.
    boot = np.array([[1, 1], [0, 2], [2, 0]], float)
    rows = {}
    for k in study.LABELS:
        a, b, c = map(int, k)
        rows[k] = np.array([0.05, 0.15]) + 0.3 * a + 0.1 * b - 0.2 * a * b + 0.3 * a * b * c
    result = scores.effects(rows, boot, [5, 95])
    assert result["total"]["mean"] == pytest.approx(0.5)
    for name, m in zip(study.FIELDS, (0.3, 0.1, 0.1), strict=True):
        x = result["settings"][name]
        assert len(x["changes"]) == 4
        assert x["mean"] == pytest.approx(m)
        assert x["interval"] == pytest.approx([m, m])
    assert result["settings"]["axial"]["range"] == pytest.approx([-0.1, 0.2])
    del rows["001"]
    with pytest.raises(ValueError, match="outcome"):
        scores.effects(rows, boot, [5, 95])


def test_per_installation_before_resampling():
    boot = np.array([[0, 2], [2, 0]], float)
    rows = {k: np.array([0.0, 1.0]) if k[1] == "0" else np.array([1.0, 0.0]) for k in study.LABELS}
    data = scores.effects(rows, boot, [5, 95])
    assert data["settings"]["axial"]["mean"] == 0.0
    assert data["settings"]["axial"]["interval"] == pytest.approx([-0.9, 0.9])
    assert data["settings"]["span"]["interval"] == [0.0, 0.0]


def test_energy_uses_same_starts_and_summed_inputs():
    boot = np.array([[1, 1], [2, 0], [0, 2]], float)
    cases = {
        k: dict(ok=np.ones((2, 1, 4), bool), cost=np.ones((2, 1, 4)), useful=np.ones((2, 1, 4)))
        for k in study.LABELS
    }
    cases["011"]["ok"][0] = False
    cases["100"]["ok"][1, 0, 3] = False
    cases["101"]["cost"][1, 0, 0] = 4
    energy = scores.shared_energy(cases, boot, [5, 95])
    assert energy["launches"] == 3 and energy["by_start"] == [1, 1, 1, 0]
    assert energy["installations"] == 1
    assert energy["totals"]["101"]["fraction"] == dict(mean=0.5, interval=[0.5, 0.5], resamples=2)
    cases["010"]["ok"][:] = False
    result = scores.shared_energy(cases, boot, [5, 95])
    assert result["launches"] == 0 and set(result["totals"].values()) == {None}
