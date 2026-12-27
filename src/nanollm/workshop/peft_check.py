"""Exercise the PEFT loader and all five delta projections at their real dimensions.

The test uses a zero base operator in each projection. It isolates the adapter
from differences in quantization, routing and the native BF16 logits.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from . import adapter


class Zero(nn.Linear):
    """Provide real weight shapes and device metadata without a multi-GB dense matrix."""

    def __init__(self, n, m):
        nn.Module.__init__(self)
        self.in_features, self.out_features = n, m
        self.register_parameter("bias", None)
        self.weight = nn.Parameter(torch.zeros(()).expand(m, n), requires_grad=False)

    def forward(self, x):
        return x.new_zeros((*x.shape[:-1], self.out_features))


class Targets(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = dict(model_type="gpt_oss", tie_word_embeddings=False)
        for name, n, m in adapter.input_output():
            obj = self
            parts = name.split(".")
            for slot in parts[:-1]:
                if not hasattr(obj, slot):
                    obj.add_module(slot, nn.Module())
                obj = getattr(obj, slot)
            obj.add_module(parts[-1], Zero(n, m))

    def prepare_inputs_for_generation(self, **kwargs):
        raise RuntimeError("Projection checks have no generation method")


@torch.no_grad()
def compare(folder, factors, info):
    from peft import PeftModel

    targets = Targets()
    wrapped = PeftModel.from_pretrained(
        targets, str(folder.resolve()), local_files_only=True, is_trainable=False
    ).eval()
    table = {}
    ids = torch.tensor(info["grammar"]["token_ids"])
    seed = torch.Generator().manual_seed(212630)
    for name, n, m in adapter.input_output():
        inputs = torch.randn(6, n, generator=seed)
        op = wrapped.get_base_model().get_submodule(name)
        y = op(inputs)
        if tuple(y.shape) != (6, m) or not torch.isfinite(y).all():
            raise ValueError("Unexpected PEFT operator output")
        raw = F.linear(F.linear(inputs, factors[name + ".A"]), factors[name + ".B"])
        if name == "lm_head":
            if torch.count_nonzero(y.index_fill(1, ids, 0)):
                raise ValueError("Untrained vocabulary logits changed")
            y = y[:, ids]
        else:
            raw = raw * (info["training"]["alpha"] / info["training"]["rank"])
        torch.testing.assert_close(y, raw, rtol=1e-5, atol=2e-6)
        table[name] = dict(
            inputs=n, outputs=m, rows=len(inputs), max_error=(y - raw).abs().max().item()
        )
    return table
