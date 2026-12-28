"""Check the last-position intervention without a GPU or checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atompile.fetch import digest


@pytest.fixture
def precision(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import check_selector_precision

    return check_selector_precision


class Gate(torch.nn.Module):
    def forward(self, x):
        values, ids = torch.topk(x, 4, dim=1)
        return x, values.softmax(1), ids


class Small:
    """The last two experts compete for one place. The fourth adds to the score."""

    def __init__(self):
        self.layer = SimpleNamespace(
            post_attention_layernorm=torch.nn.Identity(),
            mlp=SimpleNamespace(router=Gate(), experts=self.experts),
        )

    def experts(self, x, ids, weights):
        return ((ids == 3) * weights).sum(1, keepdim=True).expand_as(x)

    def score(self, values):
        return values[:, 0]

    def layer_result(self, x):
        z = self.layer.post_attention_layernorm(x)
        z = z.reshape(-1, z.shape[-1])
        _, w, ids = self.layer.mlp.router(z)
        return x + self.experts(z, ids, w).reshape_as(x)

    def __call__(self, x, lengths):
        y = x[torch.arange(len(x)), lengths - 1].clone()
        y[:, 3] += 0.01
        return self.score(self.layer_result(y[:, None])[:, 0])


def test_replace_only_the_changed_set(precision, monkeypatch):
    model = Small()
    monkeypatch.setattr(precision.stream, "block", lambda net, layer, t: model.layer_result(t))
    # Distinct lengths. The last row is in a separate microbatch. Padding is large.
    x = torch.full((3, 9, 5), 100.0)
    lengths = torch.tensor([2, 6, 8])
    x[0, 1] = torch.tensor([1.0, 0.6, 0.5, -0.004, 0.0])
    x[1, 5] = torch.tensor([1.05, 0.6, 0.5, -0.5, 0.0])
    x[2, 7] = torch.tensor([0.7, 0.6, 0.5, 0.0, -0.5])
    row = precision.probe(model, object(), x, lengths, lambda: None)
    assert row["primary_experts"] == [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 3]]
    assert row["full_experts"] == [[0, 1, 2, 4], [0, 1, 2, 4], [0, 1, 2, 3]]
    assert row["primary_gap"][0] == pytest.approx(0.006)
    assert row["full_gap"][0] == pytest.approx(0.004)
    assert row["forced"][:2] == pytest.approx([1.0, 1.05])
    assert row["forced"][2] == row["primary"][2]
    summary = precision.summarize([row], [row["primary"]], [row["full"]])
    assert summary["values"] == 3 and summary["changed_choices"] == [0]
    assert summary["remaining_changes"] == summary["different_from_committed"] == []
    assert summary["different_set"]["count"] == len(summary["route_changes"]) == 1
    assert summary["same_set"]["count"] == 2
    assert summary["original_difference"]["max_abs"] > 0.1
    assert summary["after_intervention"]["max_abs"] < 0.01
    mismatch = precision.summarize([row], [[0.0] * 3], [row["full"]])
    assert mismatch["different_from_committed"][0]["group"] == 0
    row["forced"][1] -= 0.5
    drift = precision.summarize([row], [row["primary"]], [row["full"]])
    assert drift["batch_changes"][0]["action"] == 1
    assert drift["remaining_changes"] == [0]
    assert drift["remaining_if_unchanged_scores_reused"] == []


def test_route_identity_ignores_order(precision):
    row = dict(
        primary=[0.0, 1.0],
        full=[0.05, 1.0],
        forced=[0.0, 1.0],
        primary_experts=[[1, 2, 3, 4]] * 2,
        full_experts=[[4, 1, 2, 3]] * 2,
        primary_gap=[0, 0],
        full_gap=[0, 0],
        max_residual_delta=[0, 0],
    )
    report = precision.summarize([row], [row["primary"]], [row["full"]])
    assert report["different_set"] is None
    assert report["same_set"]["count"] == 2
    row["forced"][1] += 0.5
    with pytest.raises(ValueError, match="without a changed expert set"):
        precision.summarize([row], [row["primary"]], [row["full"]])
    row["full_experts"][0] = [1, 2, 2, 4]
    with pytest.raises(ValueError, match="expert list"):
        precision.summarize([row], [row["primary"]], [row["full"]])


def test_recorded_routes_agree_with_deployment(precision):
    if not precision.OUTPUT.is_file():
        pytest.skip("Precision report pending")
    report = json.loads(precision.OUTPUT.read_bytes())
    assert report["source"] == digest(Path(precision.__file__))
    assert report["choices"] == digest(precision.data.SEAL)
    choices = json.loads(precision.data.SEAL.read_bytes())
    assert report["policies"].keys() == choices["choices"].keys()
    for name, row in report["policies"].items():
        assert not row["different_from_committed"]
        original = choices["scores"][name]
        full = choices["full_scores"][name]
        assert row["groups"] == len(original)
        assert row["values"] == sum(map(len, original))
        changed = [
            i
            for i, (a, b) in enumerate(zip(original, full, strict=True))
            if precision.best(a) != precision.best(b)
        ]
        assert row["changed_choices"] == changed
        corrected = [v.copy() for v in original]
        visited = set()
        for item in row["route_changes"]:
            i, j = item["group"], item["action"]
            assert (i, j) not in visited
            visited.add((i, j))
            assert set(item["primary_experts"]) != set(item["full_experts"])
            assert original[i][j] == item["primary"] and full[i][j] == item["full"]
            corrected[i][j] = item["forced"]
        assert row["remaining_if_unchanged_scores_reused"] == [
            i
            for i, (a, b) in enumerate(zip(corrected, full, strict=True))
            if precision.best(a) != precision.best(b)
        ]
        for item in row["batch_changes"]:
            i, j = item["group"], item["action"]
            assert (i, j) not in visited and any(k == i for k, _ in visited)
            assert original[i][j] == item["primary"] and item["forced"] != item["primary"]
            corrected[i][j] = item["forced"]
        assert row["remaining_changes"] == [
            i
            for i, (a, b) in enumerate(zip(corrected, full, strict=True))
            if precision.best(a) != precision.best(b)
        ]
        assert row["same_set"]["count"] + len(visited) == row["values"]
        for block, scores in (("original_difference", original), ("after_intervention", corrected)):
            errors = [
                abs(x - y)
                for u, v in zip(scores, full, strict=True)
                for x, y in zip(u, v, strict=True)
            ]
            assert row[block]["max_abs"] == max(errors)
            assert row[block]["mean_abs"] == pytest.approx(sum(errors) / len(errors))
