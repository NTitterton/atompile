"""Distinguish a conditional token hit from a full repair on a productive label."""

from types import SimpleNamespace

import pytest
import torch

from nanollm.rival.program import Edit, domains
from nanollm.workshop import imitation as m


def data():
    labels = [
        dict(id=str(i), reuse=reuse, parent_score=0.3, score=score, command="000" * 6)
        for i, (reuse, score) in enumerate(
            [("parent", 0.3), ("new", 0.5), ("winner", 0.3), ("new", 0.1)]
        )
    ]
    keys = [r["id"] for r in labels]
    policies = {
        name: {
            p["id"]: dict(
                target=p["command"], argmax=[int(i == 1), 0, 0, 0, int(i == 2), 0], nll=[0.5] * 6
            )
            for i, p in enumerate(labels)
        }
        for name in m.assess.names()
    }
    return labels, keys, policies


def test_groups_do_not_conflate_copying_and_engineering():
    labels, keys, policies = data()
    out = m.measure(labels[::-1], keys, policies)["sft"]
    assert {k: v["n"] for k, v in out.items()} == dict(
        all=4, unchanged=1, improved=1, tied=1, worse=1
    )
    assert out["all"]["complete"] == 2
    assert out["improved"]["correct_after_diagnosis"] == 1
    assert out["improved"]["complete"] == 0
    assert out["unchanged"]["complete"] == 1
    assert out["tied"]["correct_after_diagnosis"] == 0
    assert out["all"]["fields"]["axial"]["correct"] == 3
    assert m.counts([])["nll"] is None


@pytest.mark.parametrize(
    "variant", ("duplicate", "hold", "lost", "target", "prediction", "loss", "short", "policy")
)
def test_reject_unrelated_or_partial_joins(variant):
    labels, keys, policies = data()
    sample = policies["base"]["1"]
    if variant == "duplicate":
        labels.append(labels[0])
    if variant == "hold":
        labels[0]["score"] = 0.4
    if variant == "lost":
        labels.pop()
    if variant == "target":
        sample["target"] = "002" + "000" * 5
    if variant == "prediction":
        sample["argmax"][1] = 61
    if variant == "loss":
        sample["nll"][0] = float("inf")
    if variant == "short":
        sample["nll"].pop()
    if variant == "policy":
        policies.pop("sft")
    with pytest.raises(ValueError):
        m.measure(labels, keys, policies)


def test_reproduce_epoch_metrics():
    q = m.measure(*data())
    observed = q["base"]["all"]
    epoch = dict(validation=dict(observed, examples=observed["n"]))
    book = dict(epochs=[epoch], selected=epoch)
    m.check_selection(q, book)
    q["sft"]["all"]["fields"]["axial"]["correct"] += 1
    with pytest.raises(ValueError, match="validation results"):
        m.check_selection(q, book)


def test_extract_all_logits_including_short_last_batch():
    def multi(x, lengths):
        return torch.zeros((len(x), 6, 61)).scatter_(2, x.unsqueeze(-1), 4.0)

    def reader(batch, device):
        y = torch.tensor([[a[k % len(a)] for a in domains()] for _, k, _ in batch], device=device)
        return y, torch.ones(len(batch)), y

    editor = SimpleNamespace(tokens=torch.arange(61), multi=multi)
    items = [(None, i, str(i)) for i in range(5)]
    ticks = []
    rows = m.conditional(editor, items, 2, lambda: ticks.append(1), reader=reader)
    assert len(ticks) == 3
    assert list(rows) == [str(i) for i in range(5)]
    assert rows["3"]["argmax"] == list(Edit.parse(rows["3"]["target"]).values)
    assert m.counts(list(rows.values()))["complete"] == 5
    with pytest.raises(ValueError, match="Repeated"):
        m.conditional(editor, items + items, 5, lambda: None, reader=reader)
