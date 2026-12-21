import copy
import json
from pathlib import Path

import pytest
import torch

from nanollm.posttrain.adapter import SparseLoRA
from nanollm.posttrain.decoder import Decoder, LoRAConfig
from nanollm.posttrain.holdout import choose
from nanollm.posttrain.inference import Designer, rank, read_peft
from nanollm.search.design import as_example, save_result, solve


def test_conditional_ranking():
    scores = torch.tensor([1.5, 2.0, 0.2, 1.5, 1.8])
    report = rank(scores, [0, 3, 4], ("000", "210", "321"), 3)
    assert report["moves"] == ["321", "000", "210"]
    assert not report["unconstrained_top_is_legal"]
    assert report["legal_mass"] == pytest.approx(scores.softmax(-1)[[0, 3, 4]].sum().item())
    assert sum(report["probabilities"]) == pytest.approx(1)
    with pytest.raises(ValueError):
        rank(scores, [0, 0], ("A", "B"), 1)


@pytest.mark.parametrize("name", ["gpt-oss", "inkling"])
def test_designer_portable_peft(name, tmp_path):
    pytest.importorskip("transformers")
    from test_decoder import tiny

    torch.manual_seed(492)
    source = tiny(name)
    clean = copy.deepcopy(source)
    tokens = torch.tensor([2, 8, 18, 23, 44])
    config = LoRAConfig(2, 4, 8)
    network = Decoder(
        source, config, SparseLoRA(48, 8, source.softcap, scale=1.4, outputs=5), tokens
    )
    with torch.no_grad():
        for module in [network.action, *network.adapters.values()]:
            module.B.normal_(0, 0.02)
    network.export(tmp_path / "portable")
    loaded = read_peft(tmp_path / "portable", clean, tokens, config)

    class Codec:
        @staticmethod
        def prompt(prompt):
            return [ord(letter) % 110 for letter in prompt]

    before = Designer(source, network, Codec())
    after = Designer(clean, loaded, Codec())
    prompt = "Torque at 12 degrees"
    torch.testing.assert_close(after.logits(prompt), before.logits(prompt))
    doc = tmp_path / "portable" / "adapter_config.json"
    cfg = json.loads(doc.read_bytes())
    cfg["revision"] = "bad"
    doc.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Incompatible"):
        read_peft(tmp_path / "portable", tiny(name), tokens, config)


def test_choose_has_no_mandatory_rl_preference():
    def curve(scores):
        return [
            dict(epoch=i, validation=dict(score=x), sha256=str(i)) for i, x in enumerate(scores)
        ]

    a = curve([0.3, 0.5, 0.4])
    assert choose(a, curve([0.5, 0.5, 0.49]))[0] == "supervised"
    assert choose(a, curve([0.5, 0.51, 0.49]))[0] == "self_play"
    assert choose(a, curve([0.5, 0.44, 0.49]))[1]["self_play"]["epoch"] == 2


@pytest.mark.skipif(
    not Path("artifacts/atompile/bearings/train.parquet").exists(),
    reason="Requires simulator tables",
)
def test_cli_language_sees_only_public_fields(tmp_path):
    ex = as_example("bearing", json.loads(Path("examples/briefs/bearing.json").read_bytes()))

    class Language:
        def predict(self, prompt, actions, keep):
            assert prompt == ex.prompt and actions == ex.actions and keep == 5
            return dict(moves=list(actions[:keep]))

    state, predictions = solve(ex, 5, language=Language())
    assert len(state.history) == 5 and state.done
    assert state.best[1].utility == max(v.utility for _, v in state.history)
    out = tmp_path / "example"
    report = save_result(out, state, ex, predictions, {})
    assert (out / "design.xyz").is_file()
    xyz = (out / "design.xyz").read_text().splitlines()
    assert int(xyz[0]) == len(xyz) - 2
    assert report["all_conditions_pass"] == state.best[1].admissible
    with pytest.raises(FileExistsError):
        save_result(out, state, ex, predictions, {})
