"""Prompt boundaries, independent conditions and disposable state checks."""

from types import SimpleNamespace

import pytest
import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain.encode import save
from nanollm.workshop import shim_prefix as p


def codec():
    return SimpleNamespace(
        single=ord,
        prompt=lambda x: [3] + [ord(k) for k in x[-24:]],
        render=lambda x: x[-24:],
        encode=lambda s: [3] + [ord(k) for k in s],
        pad=0,
    )


def test_shim_text():
    text = p.prompt(p.shims.sites()["train"][0])
    assert "D 82.05 -1.00 0" in text
    assert "F 81.55 -3.75 6" in text
    assert "+0.03373 and -0.90256" in text
    assert all(
        word not in text
        for word in ("Known", "Opening", "Model", "optimal", "admissible", "train", "test.")
    )
    a, b = (set(map(p.prompt, p.shims.sites()[k])) for k in ("train", "test"))
    assert (len(a), len(b)) == (1536, 256)
    assert not a.intersection(b)


def test_shim_codec_rejects():
    sites = p.shims.sites()["test"][:4]
    t = p.tokenize(sites, codec())
    assert t.description["vocabulary"] == list(map(ord, "ABCDEF01234567"))
    assert t.lengths.tolist() == [25] * 4
    assert not t.ids[:, 25:].any()
    dup = codec()
    dup.single = lambda x: 5
    with pytest.raises(ValueError, match="Ambiguous"):
        p.tokenize(sites, dup)
    broken = codec()
    broken.encode = lambda x: [5]
    with pytest.raises(ValueError, match="boundary"):
        p.tokenize(sites, broken)
    with pytest.raises(ValueError, match="repeated"):
        p.tokenize(sites[:1] * 2, codec())
    with pytest.raises(ValueError, match="bounded"):
        p.tokenize([], codec())
    with pytest.raises(ValueError, match="reuse"):
        p.inputs("refine", None)


def test_shim_states(tmp_path):
    states = torch.zeros((1, p.WIDTH, p.DEPTH), dtype=torch.bfloat16)
    file = tmp_path / "prefix.safetensors"
    save({"hidden": states}, file)
    stamp = dict(tokens=dict(rows=1))
    atomic_json(tmp_path / "prefix.json", dict(plan=stamp, sha256=digest(file)))
    assert torch.equal(states, p.read(tmp_path, stamp)[1])
    with pytest.raises(ValueError, match="Mismatched"):
        p.read(tmp_path, dict(stamp, modified=True))
    states[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="Invalid"):
        p.validate(states, 1)
    save({"hidden": states}, file)
    with pytest.raises(ValueError, match="Mismatched"):
        p.read(tmp_path, stamp)
