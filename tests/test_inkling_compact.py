"""Check the compact expert formats without loading the whole checkpoint."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ink = pytest.importorskip("nanollm.workshop.inkling_compact")


def test_old_questions():
    ref = ink.control()
    seq = ink.old.a.questions()
    assert len(seq) == 672 and ink.old.study.seal(seq, ref["records"]) == ref["history"]
    ids = ink.selection(seq, [[0] * len(x["prompt"]) for x in seq])
    assert len(ids) == len(set(ids)) >= 26
    assert {(seq[i]["view"], seq[i]["event"]) for i in ids} == {
        (x["view"], x["event"]) for x in seq
    }
    for i in (-1, True, 24, 25):
        with pytest.raises(ValueError):
            ink.names(i)
    assert ink.names(4) == "model.llm.layers.4.mlp.experts."


def test_projection_shape():
    assert ink.N * ink.EXPERTS * ink.ROWS * (2304 + 1152) == 24461180928
    assert set(ink.CACHE) < set(range(6, 18))
    assert ink.CAP * 2**20 + ink.RESERVE < 56_000_000_000


def test_outer_scale():
    z = torch.full((2, 4, 16), 17, dtype=torch.uint8)
    a = torch.full((2, 4, 2), 0.5).to(torch.float8_e4m3fn)
    raw = [z, a, torch.tensor([2.0001, 4.0]), torch.tensor([2.0])]
    w, s, f = ink.pack(raw)
    assert torch.equal(z, w) and torch.equal(a.view(torch.uint8), s)
    assert torch.equal(f, torch.tensor([1.0, 2.0]))
    with pytest.raises(ValueError):
        ink.pack(raw[:-1] + [torch.tensor([0.0])])


def test_reference_conversion():
    try:
        from transformers.core_model_loading import Inkling2LoopDequantizeExperts
    except ImportError:
        pytest.skip("Use the pinned CUDA environment for the original converter")
    assert Inkling2LoopDequantizeExperts.EXPERTS_PER_CHUNK > 0
    a = torch.tensor([0x21, 0x87, 0x44, 0xAE], dtype=torch.uint8)
    weight = a[None, :, None].expand(2, 4, 8).clone()
    raw = [
        weight,
        torch.ones(2, 4, 1).to(torch.float8_e4m3fn),
        torch.tensor([6.0, 12.0]),
        torch.tensor([3.0]),
    ]
    y = ink.reference(raw, True, slice(0, 2))
    assert y.shape == (2, 4, 16)
    assert y[0, :, :2].tolist() == [[1.0, 2.0], [4.0, 4.0], [12.0, -0.0], [-8.0, -2.0]]
    assert torch.equal(y[0] * 2, y[1])
    z = ink.reference(
        [
            torch.ones(2, 4, 32).to(torch.float8_e4m3fn),
            torch.full((2, 4, 1), 126, dtype=torch.uint8),
        ],
        False,
        slice(0, 1),
    )
    assert z.shape == (1, 4, 32) and (z == 0.5).all()


def test_record():
    import json

    path = Path("reports/inkling-compact.json")
    if not path.exists():
        pytest.skip("Await the CUDA checks")
    d = json.loads(path.read_bytes())
    assert d["details"]["checked"] == 24461180928
    assert d["details"]["layers"] == 24
    assert d["count"] == len(d["questions"]) * 6
    assert d["source"]["loader"] == ink.digest(Path(ink.__file__))
    assert d["script"] == ink.digest(Path("scripts/workshop/inkling_compact.py"))
    ref = ink.control()
    expected = [ref["records"][i]["logits"] for i in d["questions"]]
    assert ink.d.stamp(expected) == d["logits"]
