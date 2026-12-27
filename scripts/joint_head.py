"""Release both joint design heads without representing them as LoRA checkpoints."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import check_joint_agent as replay
import joint_fit as fit
import joint_launch as lab
import joint_records as rec
import joint_results as results
import numpy as np

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.gears import joint
from nanollm.gears import joint_agent as ag
from nanollm.gears import joint_motion as jm
from nanollm.gears import joint_picker as jp

CARD = Path("cards/joint-head.md")
REPORT = Path("reports/joint-head.json")
DEST = Path("artifacts/experiments/joint-head")
STUDY = "joint-design-head-v1"
SOURCES = {
    "README.md": CARD,
    "training.json": lab.FIT,
    "settings.json": joint.CONFIG,
    "replay.json": replay.REPORT,
    **{fit.artifact(k).name: fit.artifact(k) for k in joint.LIBRARIES},
}


def count(role):
    return sum(int(np.prod(d)) for d in jp.dimensions(role).values())


def description():
    frozen = rec.load(lab.LOCK)
    trained = rec.load(lab.FIT)
    measured = rec.load(results.RESULT)
    grades = measured["test"]["entries"]
    check = rec.load(replay.REPORT)
    if (
        trained["source"]["protocol"] != joint.PIN
        or frozen["source"] != lab.prerequisites()
        or measured["lock"] != digest(lab.LOCK)
        or check["lock"] != digest(lab.LOCK)
        or check["reader"] != digest(Path(ag.__file__))
        or check["script"] != digest(Path(replay.__file__))
        or any(v["locked"] != 896 for v in check["models"].values())
    ):
        raise ValueError("Unexpected joint training, selection or analysis")
    entries = {}
    for k, ids in joint.LIBRARIES.items():
        cert = trained["models"][k]
        if digest(fit.artifact(k)) != cert["sha256"]:
            raise ValueError("Changed joint design head")
        entries[k] = dict(
            file=fit.artifact(k).name,
            sha256=cert["sha256"],
            programs=list(ids),
            fixed=cert["fixed"],
        )
    return dict(
        format=STUDY,
        training=digest(lab.FIT),
        frozen=digest(lab.LOCK),
        study=joint.PIN,
        menu=joint.MENU_PIN,
        measurement=digest(results.RESULT),
        player=ag.FORMAT,
        backbone=dict(
            id="openai/gpt-oss-120b",
            revision=jm.turn_head.REVISION,
            states=jm.turn_head.PIN,
            dimensions=jp.HIDDEN,
        ),
        first_stage=dict(
            name="motion.direct",
            weights=jm.motion_language.POLICIES["motion.direct"],
            estimates=digest(jm.TABLE),
            selectors=3,
        ),
        seeds=list(jp.SEEDS),
        request=list(jp.CONTEXT),
        candidate=list(jp.FEATURES),
        cases=list(jm.ta.CASES),
        width=jp.WIDTH,
        projection=jp.COMPACT,
        roles={
            k: dict(
                parameters_per_seed=count(k), tester=jp.role(k)[0], language_state=jp.role(k)[1]
            )
            for k in jp.RULES
        },
        entries=entries,
        test={
            k: {q: v[q] for q in ("requests", "complete", "passed", "means")}
            for k, v in grades.items()
            if k.split(".")[0] in joint.LIBRARIES and not k.endswith(".hindsight")
        },
        primary=measured["primary"],
    )


def example(folder):
    data = {}
    for name in joint.LIBRARIES:
        doc = ag.Agent.open(library=name, weights=folder).decisions(index=1)
        data[name] = dict(index=1, id=doc["id"], prompt=doc["prompt"], selected=doc["selected"])
    return data


def verify(folder):
    if set(SOURCES) | {"architecture.json", "example.json"} != integrity.head_files(STUDY):
        raise ValueError("Unregistered joint model layout")
    sha = digest(folder / "manifest.json")
    info = integrity.verify(folder, sha256=sha)
    if any(digest(folder / k) != digest(p) for k, p in SOURCES.items()):
        raise ValueError("Changed released policies or metadata")
    cfg = description()
    if cfg != json.loads((folder / "architecture.json").read_bytes()):
        raise ValueError("Different architecture")
    ex = example(folder)
    if ex != rec.load(folder / "example.json"):
        raise ValueError("Different replay example")
    return dict(
        **info,
        sources={k: digest(p) for k, p in SOURCES.items()},
        architecture=digest(folder / "architecture.json"),
        example=digest(folder / "example.json"),
        result=cfg["measurement"],
        command=digest(Path(__file__)),
    )


def build(folder):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError("Choose a fresh model directory")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        p = Path(tmp) / "model"
        p.mkdir()
        for name, origin in SOURCES.items():
            shutil.copyfile(origin, p / name)
        atomic_json(p / "architecture.json", description())
        atomic_json(p / "example.json", example(p))
        files = {
            s.name: dict(bytes=s.stat().st_size, sha256=digest(s)) for s in sorted(p.iterdir())
        }
        atomic_json(p / "manifest.json", dict(experiment=STUDY, files=files))
        report = verify(p)
        if folder.exists() or folder.is_symlink():
            raise FileExistsError("Destination occupied")
        p.rename(folder)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--verify", action="store_true")
    opt = parser.parse_args()
    if not opt.verify and (opt.out.exists() or opt.out.is_symlink()):
        raise FileExistsError("Choose a new model report")
    proof = verify(opt.dest) if opt.verify else build(opt.dest)
    rec.ensure(opt.out, proof, not opt.verify)
    print(proof["bytes"], proof["sha256"])
