"""Check the paired credit experiment on plain rows and a local causal decoder."""

import pytest
import torch

from atompile.fetch import digest
from nanollm.workshop import generate, head
from nanollm.workshop import preferences as pf


def group(grades, diagnoses=(0, 0, 0, 0)):
    return [
        dict(id="league.000.00", candidate=j + 1, grade=x, code=f"{d:03}00005900{j}000000")
        for j, (x, d) in enumerate(zip(grades, diagnoses, strict=True))
    ]


def test_compare_actions_at_identical_diagnoses():
    rows = group([0.8, 0.7, 0.1, 0.3], [0, 2, 2, 0])
    v = pf.pair(rows[::-1], 0.01)
    assert (v["winner"], v["loser"]) == (2, 3)
    assert v["scores"] == [0.7, 0.1]
    assert pf.indices([v], 0, [x["code"] for x in rows]) == [1, 2]
    with pytest.raises(ValueError, match="prompt"):
        pf.indices([v, v], 0, [x["code"] for x in rows])
    with pytest.raises(ValueError, match="Unexpected"):
        pf.indices([v], 0, [x["code"] for x in rows[::-1]])


def test_margin_order_and_completeness():
    rows = group([1.0, 0.0, 1.0, 0.0])
    v = pf.pair(rows, 0.5)
    assert (v["winner"], v["loser"]) == (1, 2)
    assert pf.pair(group([0.5, 0.505, 0.499, 0.496]), 0.01) is None
    assert pf.pair(group([0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4]), 0.01) is None
    assert pf.pair(group([0.0, 0.125, 0.125, 0.125]), 0.125)["winner"] == 2
    with pytest.raises(ValueError, match="siblings"):
        pf.pair(rows[:3], 0.01)
    rows[1]["code"] = rows[0]["code"]
    with pytest.raises(ValueError, match="Same actions"):
        pf.pair(rows, 0.01)


def test_inventory_is_invariant_to_order_and_no_leakage():
    rows = [
        dict(row, id=f"league.{i:03}.{j:02}")
        for i in range(24)
        for j in range(12)
        for row in group([0.0, 0.6, 0.5, 0.4])
    ]
    book = pf.inventory(reversed(rows))
    assert book == pf.inventory(rows)
    assert book["count"] == 288
    assert book["rounds"][1][5]["id"] == "league.001.05"
    with pytest.raises(ValueError, match="siblings"):
        pf.inventory(rows[:-1])
    with pytest.raises(ValueError, match="Unexpected"):
        pf.inventory(rows + [dict(rows[0], id="validation")])


def test_sign_scale_and_stop_gradient():
    a = torch.tensor([2.0, 3.0], requires_grad=True)
    b = a.detach().clone().requires_grad_()
    loss = pf.objective(a, b, 0.1)
    torch.testing.assert_close(loss, torch.log(torch.tensor([2.0, 2.0])))
    loss.sum().backward()
    torch.testing.assert_close(a.grad, torch.full_like(a, -0.05))
    assert b.grad is None
    assert (pf.objective(a + 1, b, 0.1) < loss).all()
    assert (pf.objective(a - 1, b, 0.1) > loss).all()


def test_likelihood_sign_and_recovery(tmp_path):
    pytest.importorskip("transformers")
    from test_program_training import setup

    _, _, lengths, hidden, model = setup()
    values = group([0.0, 0.3, 0.4, 0.1])
    choice = torch.tensor([list(pf.program.Edit.parse(r["code"]).values) for r in values])
    p = head.field_mask("cpu").float()
    p = p / p.sum(-1, keepdim=True)
    rows = hidden[:1].repeat(4, 1, 1)
    tape = generate.Tape(rows, lengths[:1].repeat(4) - 5, choice, p.repeat(4, 1, 1)).validate()
    keep = torch.tensor([0, 2])
    pair = pf.differences(model, tape, keep.tolist())
    assert pair.shape == (1,)
    torch.testing.assert_close(pair, -pf.differences(model, tape, [2, 0]))
    pred = model.multi(rows[keep], lengths[:1].repeat(2))
    v = pred.log_softmax(-1).gather(-1, choice[keep, :, None])[:, 1:].sum((1, 2))
    torch.testing.assert_close(pair[0], v[0] - v[1])
    batches = [[pf.pair(values, 0.01)], []]
    trial = tmp_path / "initial.safetensors"
    model.checkpoint(trial)

    def run(tag, pause=None):
        model = setup()[-1]
        return pf.train(
            tmp_path / tag,
            model,
            batches,
            dict(anchor=digest(trial)),
            lambda _: tape,
            lambda: None,
            pause=pause,
        )

    direct = run("complete")
    assert run("restart", (2, 0)) is None
    restarted = run("restart")
    assert restarted["adapter"] == direct["adapter"] != digest(trial)
    assert restarted["updates"] == 3
    assert restarted["epochs"][-1]["updates"][0]["mean_loss"] < 0.69315
