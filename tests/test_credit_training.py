from types import SimpleNamespace

import pytest
import torch

from nanollm.workshop import credit, filtered, study, supervised


def test_matched_examples_are_reproducible_and_blind_to_order():
    rows = [
        dict(
            id=f"{seed}.model.000.{i}",
            command=f"{i % 2:03}" + "000" * 5,
            score=float(i < 3),
            parent_score=0.5,
        )
        for seed in (1, 2)
        for i in range(6)
    ]
    ids = {r["id"] for r in rows}
    a = credit.match(rows, ids, 15)
    assert a == credit.match(reversed(rows), ids, 15)
    assert a["retained"] == 6
    assert a["strata"]["1.model.0"]["kept"] == 2
    assert a["strata"]["1.model.1"]["kept"] == 1
    for i in range(6):
        rows[i]["score"] = rows[(i + 2) % 6]["score"] if i < 4 else 1.0
    b = credit.match(rows, ids, 15)
    assert a["gain"] != b["gain"] and a["random"] == b["random"]
    with pytest.raises(ValueError, match="wrong split"):
        credit.match(rows + rows[-1:], ids, 15)
    with pytest.raises(ValueError, match="Missing"):
        credit.match(rows[1:], ids, 15)


def test_published_selection_has_full_budget_and_no_validation():
    record = filtered.masks()
    assert record["retained"] == 1147
    assert len(set(record["gain"]) & set(record["random"])) == record["shared"] == 621
    assert all(not s.startswith("725903.") for s in credit.ids())
    assert record["commands"]


def test_diagnosis_and_total_edit_gradient_weights():
    x = torch.arange(24, dtype=torch.float32).view(4, 6).requires_grad_()
    cost = filtered.weighted(x, [0, 1, 1, 0], 2)
    cost.backward()
    assert torch.equal(x.grad[:, 0], torch.ones(4))
    assert torch.equal(x.grad.sum(0), torch.full((6,), 4.0))
    assert x.grad[0, 1:].sum() == 0
    assert filtered.weighted(x, [1] * 4, 1) == x.sum()
    with pytest.raises(ValueError):
        filtered.weighted(x, [1, 1, 1, 2], 2)
    with pytest.raises(ValueError):
        filtered.weighted(x, [1], 1)


def test_filtered_fit_matches_after_restart(tmp_path):
    pytest.importorskip("transformers")
    from test_program_training import setup, tiny_fit_reader

    basic = tiny_fit_reader()

    def reader(rows, device):
        return basic([i for _, i, _ in rows], device)

    samples = [(None, i, str(i)) for i in range(10)]
    cfg = dict(study.settings()["supervise"], batch=2, microbatch=1, warmup=2, epochs=2)
    steps = supervised.order(8, cfg)

    def fit(name, stop=None):
        editor = setup()[-1]
        engine = SimpleNamespace(
            decoder=editor,
            cfg=cfg,
            steps=steps,
            phase="sft",
            validation=samples[8:],
            total=8,
            optimizer=supervised.optimize_for(editor, cfg),
            keep={"0", "1", "2", "3"},
            scale=2.0,
        )
        result = filtered.run(
            tmp_path / name,
            engine,
            samples[:8],
            dict(arm="random"),
            lambda: None,
            reader=reader,
            interrupt=stop,
        )
        return result, editor.weights()

    direct, first = fit("a")
    assert fit("b", 3)[0] is None
    resumed, second = fit("b")
    for a, b in zip(direct["epochs"], resumed["epochs"], strict=True):
        assert a["validation"] == b["validation"] and a["train"] == b["train"]
    assert resumed["epochs"][-1]["train"]["participating"] == 4
    assert all(torch.equal(v, second[k]) for k, v in first.items())
