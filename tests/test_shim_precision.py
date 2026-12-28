"""Separate changes in selected experts from changes of a mounting decision."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def precision(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import check_shim_precision as check

    return check


def data():
    ids = torch.tensor([[0, 1, 2, 3], [0, 2, 3, 4], [1, 2, 3, 5]])
    gates = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 1.0, 1.0, 0.0],
            [0.0, 2.0, 1.0, 1.0, 0.0, 1.0],
        ]
    )
    base = torch.zeros(3, 14)
    base[:, 0] = 1
    base[:, 6] = 9  # Digit logits do not take part in the choice.
    return dict(experts=ids, gate=gates, value=base, residual=torch.ones(3, 5))


def test_account_for_effects_on_neighbors(precision):
    primary, other = data(), data()
    other["experts"][0, 3] = 4
    other["experts"][1] = torch.tensor([4, 3, 2, 0])
    other["residual"][2, 3] = 0.1
    other["value"][0, 4] = 3
    other["value"][2, 2] = 4
    forced = primary["value"].clone()
    forced[0, 4] = 2
    forced[1, 5] = 3
    a = precision.result(primary, other, forced)
    r = precision.summary([a, a])
    assert r["items"] == 6 and r["tied_boundary"] == r["same_residual"] == r["different_sets"] == 2
    assert r["different_action"] == r["still_different"] == 4
    assert r["other_input_affected"] == 2
    assert r["mean_max_logit_change"] == [3.0, 1.0]
    assert [row["index"] for row in r["decisions"]] == list(range(6))
    assert r["decisions"][3]["forced"] == r["decisions"][3]["right"] == 4


def test_permutation_of_experts_is_the_same_set(precision, monkeypatch):
    primary, other = data(), data()
    other["experts"] = other["experts"].flip(1)
    monkeypatch.setattr(
        precision.probe, "apply_set", lambda *a: pytest.fail("changed a permutation")
    )
    fixed = precision.substitute(None, primary, other)
    r = precision.summary([precision.result(primary, other, fixed)])
    assert r["different_sets"] == r["different_action"] == 0
    assert r["mean_max_logit_change"] is None


def test_switch_only_changed_sets(precision, monkeypatch):
    primary, other = data(), data()
    other["experts"] = other["experts"].flip(1)
    other["experts"][0, 0] = 4

    def change(model, original, ids):
        assert original is primary
        assert torch.equal(ids[0], other["experts"][0])
        assert torch.equal(ids[1:], primary["experts"][1:])
        return original["value"]

    monkeypatch.setattr(precision.probe, "apply_set", change)
    assert precision.substitute(None, primary, other) is primary["value"]


def test_reject_changed_shape_and_nonfinite(precision):
    primary, other = data(), data()
    with pytest.raises(ValueError):
        precision.result(primary, dict(other, experts=torch.zeros(1, 4)), primary["value"])
    other["value"][0, 2] = float("nan")
    with pytest.raises(ValueError):
        precision.result(primary, other, primary["value"])
