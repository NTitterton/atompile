"""Keep both model and observation order visible in the inspection trace."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import inspection_players as choices  # noqa: E402


def test_both_orders():
    first = choices.sequence(False)
    assert len(first) == 8 and first[0] == ("observed", 0) and first[-1] == ("shifted", 3)
    assert first[::-1] == choices.sequence(True)
    keys = choices.order(False)
    assert len(keys) == 19 and keys[0] == "base"
    assert keys[::-1] == choices.order(True)
    assert tuple(keys) == tuple(choices.game.WIDTH)
    widths = choices.game.WIDTH
    assert 512 * sum(widths.values()) * 4 + 5000 < choices.BLOCK_BYTES
    assert 4 * choices.game.TOTAL * 4 // 3 + 5000 < choices.game.LIMIT


class Toy:
    def __init__(self):
        self.active = {
            f"projection_{i}.lora_{letter}.weight": torch.ones(i + 1)
            for i in range(4)
            for letter in ("A", "B")
        }

    def factors(self):
        return self.active


def test_frozen_weights_after_reverse():
    model = Toy()
    choices.zero(model)
    for k, v in model.factors().items():
        assert bool(v.any()) == ("lora_A" in k)
    model.active.pop("projection_0.lora_B.weight")
    with pytest.raises(ValueError):
        choices.zero(model)


def test_output_paths_do_not_overlap(tmp_path):
    assert (
        choices.paths(tmp_path, "observed", 0, False)[0]
        == choices.paths(tmp_path, "observed", 0, True)[0]
    )
    receipts = {
        choices.paths(tmp_path, mode, i, reverse)[1]
        for mode, i in choices.sequence(False)
        for reverse in (False, True)
    }
    assert len(receipts) == 16
    for mode, i in [("train", 1), ("shifted", 4), ("observed", False)]:
        with pytest.raises(ValueError):
            choices.paths(tmp_path, mode, i, True)
