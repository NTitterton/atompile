"""CPU deployment of the eight-neighbor controls for prescribed speed and steady torque."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

from atompile.resources import GEAR_LOOKUP, MOTOR_LOOKUP
from nanollm import demo
from nanollm.synthesis.design import validate

from . import physical
from .arena import N
from .neighbors import Nearest

SHA256 = "ddc275d8fee7a8dcf7a9703e4e8fa7e7c107a61d0da4805f6cdf55676cd2a760"
SIZE = 2954240
MOTOR_SHA256 = "f4fd67626aad29e5ece8fe6fd8bd04fdbca55dafc337a0bc8d14b8bca5d6d900"
MOTOR_SIZE = 2979509


def check_support(request):
    if request.support not in (6, 10):
        raise ValueError(
            "The neighbor model was fitted at support limits of 6 and 10 nN. Choose one of those limits."
        )


class Lookup:
    """Rank complete programs with the same coordinates and ties used at evaluation."""

    def __init__(self, path=None, *, powered=False):
        self.powered = powered
        self.digest = MOTOR_SHA256 if powered else SHA256
        if path is None:
            path = MOTOR_LOOKUP if powered else GEAR_LOOKUP
        with gzip.open(path, "rb") as stream:
            raw = stream.read((MOTOR_SIZE if powered else SIZE) + 1)
        if hashlib.sha256(raw).hexdigest() != self.digest:
            raise ValueError("The bundled gear lookup model changed")
        data = json.loads(raw)
        self.archive = data["archive"]
        self.source = data["source"]
        observations = []
        for key, pair, span, axial, load, pitch, support, goal, scores in data["vectors"]:
            observations.append(
                SimpleNamespace(
                    request_id=key,
                    pair=pair,
                    span=span,
                    axial=axial,
                    load=load,
                    pitch=pitch,
                    support=support,
                    goal=goal,
                    values=scores,
                )
            )
        train = SimpleNamespace(
            split="train", observations=observations, utility=lambda r, i: r.values[i]
        )
        self.model = Nearest(train, data["config"])

    def rank(self, request):
        check_support(request)
        query = SimpleNamespace(
            **request.record()["window"], support=request.support, goal=request.goal
        )
        ids = self.model.neighbors(query)
        estimates = [
            math.fsum(self.model.values[key][i] for key in ids) / len(ids) for i in range(N)
        ]
        programs = physical.programs(request.window, self.archive)
        return dict(
            policy="eight-neighbor-motor" if self.powered else "eight-neighbor",
            lookup_sha256=self.digest,
            source_sha256=self.source,
            neighbor_ids=list(ids),
            trained_motor=self.powered,
            ranked=[
                dict(library_index=i, program=programs[i], training_utility=estimates[i])
                for i in sorted(range(N), key=lambda j: -estimates[j])
            ],
        )


def worker(spec, model, powered, settings):
    """Use the private CAD and kernel directory prepared by portable()."""
    from nanollm.gears import pair_view

    from .design import compose

    out = Path("out")
    compose(spec, out, lookup=Lookup(Path(model), powered=powered), **settings)
    pair_view.export([out], out / "prescribed.html", ["Prescribed speed"])
    shutil.copyfile(demo.NOTICE, out / demo.NOTICE.name)


def portable(spec, dest, *, powered=False, **settings):
    """Run the installed CPU designer from any working directory, including offline."""
    check_support(validate(spec))
    model = MOTOR_LOOKUP if powered else GEAR_LOOKUP
    if settings.get("motor") is None:
        settings["motor"] = powered
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh output directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp)
        demo.inputs(work, demo.DRIVE_PREVIEW.parents[2])
        demo.kernels(work, motor=bool(settings.get("motor")))
        demo.invoke(work, [spec, str(model.resolve()), powered, settings], lookup=True)
        out = work / "out"
        result = physical.read(out / "pair.json")
        if settings.get("motor"):
            result["motor"] = physical.read(out / "motor.json")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"{dest} appeared during simulation")
        out.rename(dest)
    return result
