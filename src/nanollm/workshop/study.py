"""The prospective six-token adapter study."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from atompile.fetch import digest
from nanollm.posttrain.backbone import metadata
from nanollm.rival import game, repair

CONFIG = game.ROOT / "configs/repair-training.json"
PIN = "f63e3a32334204941a621d43a8301f2630e972d04e2749ca2d06e6a5d07fc193"
ROOT = Path("runs/repair-training")


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed repair-training study")
    data = json.loads(CONFIG.read_bytes())
    if (
        data["rivals"] != game.PIN
        or data["repairs"] != repair.PIN
        or data["revision"] != metadata(data["model"])["revision"]
    ):
        raise ValueError("Unexpected model, game or control study")
    cfg = game.settings()["training"]
    rows = data["examples"]
    if (
        rows["train"] + rows["validation"] != cfg["seeds"]
        or sorted(rows["arms"]) != sorted(cfg["arms"])
        or any(data["league"][k] != cfg[k] for k in ("children", "offers", "dt", "pitches"))
    ):
        raise ValueError("Unexpected replay sources")
    return data


def identity(modules):
    return dict(protocol=PIN, modules={m.__name__: digest(Path(m.__file__)) for m in modules})
