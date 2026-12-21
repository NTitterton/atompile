"""Run PEFT on recorded final states and compare every output of the placement adapters.

The stand-in for the frozen projection returns the saved GPT-OSS logits at the
75 token IDs. Every excluded logit receives the same sentinel, to check that
PEFT adds exactly zero there. This tests the full-size output adapter only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import peft
import torch
from torch import nn

from atompile.fetch import digest
from nanollm.gears import turn_exam as exam
from nanollm.gears import turn_head as heads
from nanollm.gears.tournament import fingerprint


class RecordedProjection(nn.Linear):
    """Supply saved logits through the same interface as a frozen output layer."""

    def __init__(self):
        super().__init__(heads.ta.WIDTH, heads.VOCAB, bias=False, device="meta")
        # Match the published matrix dimensions without allocating a second projection.
        shape = self.out_features, self.in_features
        self.weight = nn.Parameter(torch.zeros(1).expand(*shape), requires_grad=False)
        self.tokens = torch.tensor(heads.tokens())
        self.native = None

    def forward(self, x):
        if self.native is None or self.native.shape != (len(x), len(self.tokens)):
            raise ValueError("Missing saved logits")
        out = x.new_ones(len(x), self.out_features)
        out[:, self.tokens] = self.native
        return out


class Recorded(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = RecordedProjection()
        self.config = {"model_type": "gpt_oss", "tie_word_embeddings": False}

    def prepare_inputs_for_generation(self, **kw):
        raise NotImplementedError("Only saved states are available")


@torch.inference_mode()
def check(folder, states, expected=None):
    model, sha = heads.peft(folder)
    base = Recorded()
    frozen = base.lm_head
    wrapped = peft.PeftModel.from_pretrained(base, str(folder), local_files_only=True).eval()
    layer = wrapped.get_base_model().lm_head
    selected = frozen.tokens
    x = torch.tensor(states["hidden"])
    native = torch.tensor(states["native"])
    scores = []
    for i in range(0, len(x), 32):
        frozen.native = native[i : i + 32]
        z = layer(x[i : i + 32])
        scores.append(z[:, selected].clone())
        z[:, selected] = 1.0
        if not (z == 1.0).all():
            raise ValueError("PEFT changed token logits outside the placement menu")
    observed = torch.cat(scores).numpy()
    # Compare the actual PEFT layer with the independent double-precision CPU computation.
    source = expected if expected is not None else model
    reference = source.logits(states, 1.0, double=True)
    maximum = float(np.abs(reference - observed).max())
    if not 0 <= maximum <= 0.002:
        raise ValueError("Output adapter changed logits beyond tolerance")
    chosen = observed.argmax(-1)
    # Compare decisions to the actual deployment precision. Keep the error
    # check above independent of the accumulation order of the float32 layer.
    guessed = source.logits(states, 1.0).argmax(-1)
    return dict(
        weights=sha,
        requests=len(x),
        frozen=heads.VOCAB - len(selected),
        differences=int(np.count_nonzero(chosen != guessed)),
        maximum=maximum,
        choices=fingerprint([heads.ta.CODES[k] for k in chosen]),
    )


def cases(groups, folder):
    if folder:
        yield "peft", folder, None
        return
    for group in groups:
        for policy in heads.GROUPS[group]:
            for seed in heads.SEEDS:
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / "adapter"
                    record = heads.expand(path, policy, seed)
                    (source,), pin = heads.select(policy, seed)
                    if pin != record["control"] or record["adapter"] != digest(
                        path / "adapter_model.safetensors"
                    ):
                        raise ValueError("Adapter changed during expansion")
                    yield f"{policy}.{seed}", path, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--groups", nargs="+", choices=tuple(heads.WEIGHTS))
    source.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, help="New file to save the complete measurements")
    args = parser.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    data = heads.states_for(exam.questions())
    output = {}
    for name, path, source in cases(args.groups, args.adapter):
        if name in output:
            raise ValueError("Duplicate group")
        result = check(path, data, source)
        output[name] = result
        print(name, result["requests"], result["differences"], result["maximum"], flush=True)
    total = sum(v["requests"] for v in output.values())
    changed = sum(v["differences"] for v in output.values())
    if args.out:
        report = dict(
            script=digest(Path(__file__)),
            states=heads.PIN,
            tokens=heads.MAPPING,
            peft=peft.__version__,
            torch=torch.__version__,
            decisions=total,
            changed=changed,
            adapters=output,
        )
        with args.out.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print(total, "decisions,", changed, "changed")
    if changed:
        raise ValueError("Investigate changed choices before using the expanded policy")


if __name__ == "__main__":
    main()
