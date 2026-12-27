"""Layout, prefix and prompt checks for the policy trained in short episodes."""

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from test_repair_comparison import generations
from test_repair_release import TOKENS, abort

from atompile import integrity
from atompile.fetch import digest
from nanollm.rival import command, game
from nanollm.workshop import (
    adapter,
    assess,
    episodes,
    reset_test,
    study,
    traces,
    transformers_policy,
)
from nanollm.workshop import reset_publication as bundle


def test_reset_uses_own_120b_factors(tmp_path, monkeypatch):
    gen = torch.Generator().manual_seed(1107)
    params = {
        name: torch.randn(shape, generator=gen) * 0.01 for name, shape in adapter.shapes().items()
    }
    path = tmp_path / "final.safetensors"
    save_file(params, path)
    root = tmp_path / "model"
    with pytest.raises(ValueError):
        adapter.write(root, {"reset": path}, TOKENS, layout={"reset": "../other"})
    info = adapter.write(root, {"reset": path}, TOKENS, layout=bundle.PATHS)
    listed = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert len(listed) == 3 and listed <= integrity.head_files(integrity.RESET)
    assert info["paths"] == {"reset": "."}
    with pytest.raises(ValueError, match="architecture"):
        adapter.read(root, info, {"reset": digest(path)})
    restored = adapter.read(root, info, {"reset": digest(path)}, layout=bundle.PATHS)
    assert all(torch.equal(restored["reset"][name], v) for name, v in params.items())

    pytest.importorskip("peft")
    from transformers import GptOssConfig

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import hf_probe

    monkeypatch.setattr(bundle, "check_bundle", lambda folder, sha: (dict(sha256=sha), info, {}))
    tok = SimpleNamespace(encode=lambda *a, **kw: TOKENS)
    policy = transformers_policy.RepairPolicy(
        hf_probe.skeleton(GptOssConfig()), tok, root, sha256="b" * 64, policy="reset"
    )
    assert len(hf_probe.compare(policy.model, root)) == 10
    assert set(command.POLICIES) == {"base", *transformers_policy.BUNDLES}


def test_reject_different_shared_checkpoint():
    first = episodes.original()
    later = copy.deepcopy(first)
    spec = episodes.settings()
    later.update(
        branch=episodes.recipe(first), new_launches=5280, protocol=episodes.PIN, adapter="second"
    )
    origin = dict(
        protocol=episodes.PIN,
        slots=reset_test.SLOTS,
        reset="second",
        reference=dict(
            updates=spec["inputs"]["repair-league"],
            supervised=spec["inputs"]["repair-supervised"],
            league=first["adapter"],
            base=study.settings()["revision"],
        ),
    )
    bundle.verify_training(later, origin)
    later["rounds"][1]["seal"] = "0" * 64
    with pytest.raises(ValueError, match="prefix"):
        bundle.verify_training(later, origin)


def test_second_half_example_has_the_right_installation(tmp_path, monkeypatch):
    monkeypatch.setattr(game, "launch", abort)
    name = reset_test.sessions().start
    origin = {"model": "unit"}
    with ThreadPoolExecutor(2) as pool:
        assess.repairs(tmp_path, [name], origin, pool, generations)
    with pytest.raises(ValueError, match="starting"):
        list(traces.gpt(tmp_path, [name], origin))
    row = next(traces.gpt(tmp_path, [name], origin, eligible=reset_test.sessions()))
    assert row["agent"] == "base"
    entry = dict(row, agent="reset")
    assert bundle.audit_session(entry).finished
    with pytest.raises(ValueError, match="second-half"):
        bundle.audit_session(dict(entry, index=0))
    with pytest.raises(ValueError, match="second-half"):
        bundle.audit_session(dict(entry, agent="random"))
    row["replies"][0]["prompt"] = "unrelated"
    with pytest.raises(ValueError, match="observations"):
        bundle.audit_session(entry)
