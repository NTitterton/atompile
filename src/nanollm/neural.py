"""Optional independent validator for finite, neutral systems on the Spark."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from atompile.fetch import client, digest

MODEL = "isayevlab/aimnet2-wb97m-d3"
REVISION = "9f251a1400101048e2a71f4d28e3c5116bde18eb"
HASHES = {
    "config.json": "ef90b876381bf73f336570abd70f39ac781a06231a65ce804ffc3796df9009bd",
    "ensemble_0.safetensors": "930f3f32a14202ddb3d7c90d5ab0e4f22da880e33e5dcd144b13503aa27de4f5",
    "ensemble_1.safetensors": "d4d45344c96fefee4067597ccc33103c60398cfbbcf4052008ace8eb6d0bcd3f",
    "ensemble_2.safetensors": "ff9b2b8f5b7c3be9ca02d1a8a96127a94e2988a2cc18d02afd854f5061915157",
    "ensemble_3.safetensors": "3475a7c49186a41e244af899aa69b9d4e4253c8b0ae3189c9ec11f5fd7ec0263",
}


def weights(root: Path):
    folder = root / REVISION
    folder.mkdir(exist_ok=True, parents=True)
    with client() as pool:
        for name, sha in HASHES.items():
            path = folder / name
            if not path.exists():
                resp = pool.get(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}")
                resp.raise_for_status()
                if hashlib.sha256(resp.content).hexdigest() != sha:
                    raise ValueError(f"Unexpected {name} contents")
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(resp.content)
                tmp.replace(path)
            if digest(path) != sha:
                raise ValueError(f"Unexpected local model file {path}")
    return folder.resolve()


class Ensemble:
    def __init__(self, root=Path(".local/aimnet"), device="cuda", members=4):
        from aimnet.calculators import AIMNet2Calculator

        if not 1 <= members <= 4:
            raise ValueError("Need one to four ensemble members")
        self.device = device
        local = weights(root)
        self.models = [
            AIMNet2Calculator(str(local), device=device, ensemble_member=m) for m in range(members)
        ]

    def batches(
        self, xyz: np.ndarray, z: np.ndarray, batch=8
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Return [member, frame, ...] energies (eV) and Cartesian forces (eV/Å)."""
        import torch

        if xyz.shape != (len(xyz), len(z), 3) or not np.isin(z, [1, 6]).all() or batch < 1:
            raise ValueError("Expected a batch of finite C/H assemblies")
        if not np.isfinite(xyz).all():
            raise ValueError("Non-finite coordinates")
        numbers = torch.as_tensor(z.astype(np.int64), device=self.device)
        for start in range(0, len(xyz), batch):
            points = torch.as_tensor(
                xyz[start : start + batch], dtype=torch.float32, device=self.device
            )
            inputs = {
                "coord": points,
                "numbers": numbers.expand(len(points), -1).contiguous(),
                "charge": torch.zeros(len(points), device=self.device),
            }
            values = [
                m({key: val.clone() for key, val in inputs.items()}, forces=True)
                for m in self.models
            ]
            e = (
                torch.stack([a["energy"].reshape(-1).detach() for a in values])
                .double()
                .cpu()
                .numpy()
            )
            f = torch.stack([a["forces"].detach() for a in values]).double().cpu().numpy()
            if e.shape != (len(self.models), len(points)) or f.shape != (
                len(self.models),
                *points.shape,
            ):
                raise ValueError(f"Wrong dimensions for AIMNet output {e.shape} {f.shape}")
            if not np.isfinite(f).all() or not np.isfinite(e).all():
                raise ValueError("Non-finite AIMNet result")
            yield e, f
