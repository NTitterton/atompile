"""Check that only matched real positions enter the prefix comparison."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import probe_shim_prefix

    return probe_shim_prefix


def states():
    return dict(
        out=torch.zeros(3, 5, 4),
        attention=torch.zeros(3, 5, 4),
        routes=torch.arange(3).expand(3, 5, 3).clone(),
        weights=torch.ones(3, 5, 3),
    )


def test_mask_and_last(probe):
    original, changed = states(), states()
    changed["out"][0, 0, 0] = 1
    changed["out"][0, 1, 1] = 0.5
    changed["out"][0, 2, 0] = 9
    changed["out"][1, 3, 0] = 9
    changed["attention"][1, 1, 0] = 1
    changed["attention"][2, 1, 1] = 2
    changed["routes"][0, 1] = torch.tensor([2, 1, 0])
    changed["routes"][1, 1] = torch.tensor([3, 1, 0])
    changed["routes"][2, 3] = torch.tensor([5, 6, 7])
    changed["weights"][2, 0, 1] = 2
    a = probe.compare(original, changed, torch.tensor([2, 3, 1]))
    assert a == dict(
        out=2,
        out_max=1,
        attention=1,
        attention_max=1,
        last_queries=1,
        expert_sets=1,
        ordered_routes=2,
        weights=1,
        weights_max=1,
    )
    for lengths in ([2, 3, 0], [2, 3, 6], [2, 3]):
        with pytest.raises(ValueError):
            probe.compare(original, changed, torch.tensor(lengths))
    changed["out"][1, 1, 1] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        probe.compare(original, changed, torch.tensor([2, 3, 1]))


def test_variants(probe):
    ids = torch.arange(16 * 7).reshape(16, 7)
    tokens = SimpleNamespace(
        ids=ids, lengths=torch.arange(16) % 4 + 2, description={"vocabulary": [871]}
    )
    orders = probe.predict_inputs(tokens)
    assert torch.equal(orders["single"], ids[:8])
    assert torch.equal(orders["reverse"].flip(0), orders["group"])
    assert torch.equal(orders["identical"], ids[:1].expand(8, -1))
    assert torch.equal(orders["neighbors"][0], ids[0])
    assert not (orders["neighbors"][1:] == ids[1:8]).any()
    for i in range(8):
        end = tokens.lengths[i]
        assert torch.equal(orders["future"][i, :end], ids[i, :end])
        assert (orders["future"][i, end:] == 871).all()
    tokens.lengths[3] = 7
    with pytest.raises(ValueError):
        probe.predict_inputs(tokens)


def test_capture_hook_cleanup(probe, monkeypatch):
    block = SimpleNamespace(
        post_attention_layernorm=torch.nn.Identity(),
        mlp=SimpleNamespace(experts=torch.nn.Identity()),
    )

    def failure(*args):
        raise RuntimeError("interrupt after hook")

    monkeypatch.setattr(probe.stream, "block", failure)
    with pytest.raises(RuntimeError, match="interrupt"):
        probe.capture(None, block, None)
    for m in (block.post_attention_layernorm, block.mlp.experts):
        assert not m._forward_pre_hooks


def test_recorded_prefix(probe):
    report = json.loads(probe.REPORT.read_bytes())
    assert probe.digest(Path(probe.__file__)) == report["script"]
    assert probe.digest(probe.REFERENCE) == report["reference"]
    assert len(report["lengths"]) == 8
    assert len(report["blocks"]) == 35
    assert set(report["base"]) == {"last", "single"}
    for i, b in enumerate(report["blocks"]):
        assert b["block"] == i + 1
        assert set(b) == {
            "block",
            "direct",
            "single",
            "future",
            "reverse",
            "identical",
            "neighbors",
        }
        for key, x in b.items():
            if key == "block":
                continue
            n = 1 if key in ("identical", "neighbors") else 8
            assert 0 <= x["last_queries"] <= n
            assert 0 <= x["expert_sets"] <= x["ordered_routes"] <= sum(report["lengths"][:n])
            for metric in ("out", "attention", "weights"):
                assert 0 <= x[metric] <= sum(report["lengths"][:n])
                assert (x[metric] == 0) == (x[metric + "_max"] == 0)
    assert report["blocks"][0]["direct"] == report["blocks"][0]["single"]


def test_route_intervention(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import shim_dispatch as d

    def experts(x, i, w):
        # Deliberately make the chosen operator sensitive to dispatch counts.
        return x + w + i.sum()

    def record(a, b):
        x = torch.tensor([[7.0], [a]])
        i = torch.tensor([[0], [b]])
        w = torch.ones_like(x)
        output = experts(x, i, w)
        return dict(inputs=(x, i, w), residual=x, output=output, block=x + output)

    valid = torch.tensor([True, False])
    a, b = record(1.0, 1), record(9.0, 3)
    result = d.interventions(experts, a, b, valid)
    assert result["values_match_original"] and result["routing_matches_alternate"]
    assert result["unpadded_equal"] and result["kept"] == 1 and result["outside"] == 1
    assert result["block"]["ids_only"]["max"] == 2
    assert result["block"]["values_only"]["max"] == 0
    b["inputs"][0][0] += 1
    with pytest.raises(ValueError, match="matched token"):
        d.interventions(experts, a, b, valid)


def test_dispatch_report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import shim_dispatch as d

    result = json.loads(d.REPORT.read_bytes())
    assert result["source"] == d.digest(Path(d.__file__))
    assert d.digest(d.TRACE) == result["reference"] == d.PIN
    first = json.loads(d.TRACE.read_bytes())["blocks"][0]
    assert first["reverse"]["out"] == 0 and first["future"]["attention"] == 0
    assert result["outside"] == result["outside_ids_changed"] == 301
    assert result["kept"] == 2771 and result["routing_matches_alternate"]
    assert result["values_match_original"] and result["unpadded_equal"]
    assert result["block"]["alternate"] == result["block"]["ids_only"]
    assert result["block"]["alternate"]["rows"] == first["future"]["out"] == 316
    assert result["block"]["values_only"]["rows"] == 0
