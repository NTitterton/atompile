"""Exercise all four Shims adapters on synthetic payoffs and discard the weights."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from nanollm.posttrain import backbone
from nanollm.workshop import blocks, shims
from nanollm.workshop import shim_audit as audit
from nanollm.workshop import shim_fit as fit


def run(cache, checkpoints, guard):
    # Draw artificial bits. Neither the mechanical labels nor test prompts are read.
    n = 32
    bits = np.random.default_rng(2731507).integers(0, 2, (n, 6, 8), dtype=np.uint8)
    bits[0] = 0
    seed = shims.settings()["fit"]["seeds"][0]
    codec, info, hidden, lengths = fit.setup(cache, "train", checkpoints)
    scratch = dict(training=hashlib.sha256(bits.tobytes()).hexdigest(), activations=info["sha256"])
    with (
        TemporaryDirectory(dir=cache) as tmp,
        blocks.Guard(mib=fit.CAP_MIB, reserve=fit.RESERVE, local=guard) as check,
    ):
        start = time.monotonic()
        root = Path(tmp)
        net = blocks.Weights(backbone.checkpoint("gpt-oss", checkpoints))
        torch.manual_seed(seed)
        # Allocate the full state tensor to check the peak including the resident prefix.
        active = hidden.cuda()
        states = fit.States(active[:n], lengths[:n].cuda())
        base = fit.Player(net, codec)
        args = root, net, codec, states, bits, seed, check, base
        result = fit.fitting_seed(*args, **scratch)
        if fit.fitting_seed(*args, **scratch) != result:
            raise ValueError("Seed resume did not recover the original record")
        folder = root / str(seed)
        audit.validate_files(folder, result, seed, **scratch)
        y = fit.fit.reader(folder / "scores.safetensors")
        history = fit.fit.reader(folder / "trace.safetensors")
        checked = audit.check_trace(
            bits, seed, result["history"], history, y["supervised"].numpy(), lengths[:n].numpy()
        )
        for role in fit.POLICIES:
            base.use(fit.fit.reader(folder / (role + ".safetensors")))
            z, other = fit.score(net, base, states, check, alternate=True)
            sl = slice(6, None) if role == "tester" else slice(None, 6)
            if not torch.equal(z[:, sl].cpu(), y[role]):
                raise ValueError("Reloading adapter moved its own scores")
            print("reloaded", role, blocks.residual(z[:, sl], other[:, sl]))
        print("synthetic only", checked, blocks.stats(), "seconds", time.monotonic() - start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir", type=Path, help="Verified Shims training prefix")
    p.add_argument("--checkpoints", type=Path, default=backbone.CHECKPOINTS)
    p.add_argument("--guard-service", action="store_true")
    args = p.parse_args()
    run(args.dir, args.checkpoints, args.guard_service)


if __name__ == "__main__":
    main()
