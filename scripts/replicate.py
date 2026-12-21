"""Training-seed sensitivity on the frozen task split. Never overwrites the primary model."""

import json
from pathlib import Path

import numpy as np
import torch

from nanollm.evaluation import evaluate
from nanollm.policy import Policy
from nanollm.training import fit, prepare, read_scans

SEEDS = (42, 17, 89, 113, 2026)


def main():
    data = Path("artifacts/atompile")
    cache = Path(".local/features")
    groups = prepare(read_scans(data, "train"), read_scans(data, "validation"), cache)
    rows = []
    for seed in SEEDS:
        destination = Path(".local/replicas") / str(seed)
        model = fit(*groups, dest=destination, seed=seed)
        if seed == 42:
            saved = Policy.load(Path("weights/model.safetensors"))
            if any(
                not torch.allclose(x, y, rtol=1e-5, atol=1e-6)
                for x, y in zip(
                    saved.state_dict().values(), model.state_dict().values(), strict=True
                )
            ):
                raise ValueError("Initial run did not reproduce on this machine")
        test = evaluate(data, destination, "test", cache)
        rows.append(
            {
                "seed": seed,
                **{
                    k: v
                    for k, v in test["summary"].items()
                    if k.startswith(("supervised", "self_play"))
                },
            }
        )
    out = {
        "runs": rows,
        "means": {
            name: {
                k: float(np.mean([row[name][k] for row in rows]))
                for k in ("feasible", "optimal", "mean_rank", "feasible_cost_gap")
            }
            for name in ("supervised", "self_play", "supervised_verify5", "self_play_verify5")
        },
    }
    print(json.dumps(out["means"], indent=2))
    Path("reports/replicates.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
