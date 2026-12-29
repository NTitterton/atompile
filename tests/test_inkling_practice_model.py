"""One complete prompt per frozen Inkling call. Select the final state only."""

import pytest
import torch

from nanollm.workshop import inkling_practice as p


class Frozen:
    def hidden(self, x):
        assert x.shape[0] == 1 and not torch.is_grad_enabled()
        return x[:, :, None].expand(-1, -1, 8)

    def logits(self, x):
        assert x.shape == (1, 8)
        return x.float() + torch.arange(8)


def test_final_state_and_alphabet():
    calls = []
    got = p.choices(
        Frozen(),
        [[100, 2, 3], [0, 4], [7]],
        list(range(2, 8)),
        lambda: calls.append(1),
        device="cpu",
    )
    assert calls == [1] * 3 and got == [[float(k + j) for k in range(2, 8)] for j in [3, 4, 7]]
    with pytest.raises(ValueError):
        p.choices(Frozen(), [[1]], list(range(7)), lambda: None, device="cpu")
