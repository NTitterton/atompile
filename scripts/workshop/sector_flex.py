"""Run matched Sectors AIREBO probes after the original public study."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import sector_answers as a

if __package__:
    from . import flex_conditioned as probe
else:
    import flex_conditioned as probe

panel = probe.panel
score = probe.score
SELECTION = "4b560f9a50917ba5bf7c6ad920ea9302f02dac3fefa392edb1145e6a21957277"
FOLDER = Path("runs/sector-flex")
RESULTS = Path("reports/sector-flex.json")
AUDIT = Path("reports/sector-flex-audit.json")

FAILURES = (
    "Excessive displacement or invalid coordinates",
    "Inconsistent forces",
    "Non-finite state",
    "Non-finite energy",
    "Non-finite energy or force",
    "Invalid force evaluation",
    "Atoms moved during static measurement",
)


def settings(pin):
    """Pin the scoring rules and the calibrated solver before using test drawings."""
    if digest(panel.SPEC) != pin:
        raise ValueError("Changed sector response specification")
    cfg = json.loads(panel.SPEC.read_bytes())
    if (
        cfg["selection"] != SELECTION
        or cfg["menus"] != panel.MENUS
        or cfg["target"] != score.TARGET
        or cfg["loads"] != list(score.LOADS)
        or cfg["calibration"] != digest(probe.REFERENCE)
        or cfg["measure"] != digest(Path(__file__))
        or cfg["plan"] != digest(Path(panel.__file__))
    ):
        raise ValueError("Different drawing or measurement policy")
    ref = json.loads(probe.REFERENCE.read_bytes())
    if any(ref[k] != v for k, v in probe.evidence().items()):
        raise ValueError("Changed reference solver")
    response = ref["reference"]
    result = score.stiffness([response["zero"], *response["arcs"]["0"]["rows"]], cfg["limits"])
    if result != ref["check"] or result["status"] != "resolved":
        raise ValueError("Unresolved reference measurement")
    return cfg


def conditions(key, choices, report):
    cfg = settings(key)
    a.seal("test", choices)
    if digest(a.REPORT) != report:
        raise ValueError("Expected the final Sectors evaluation")
    study = json.loads(a.REPORT.read_bytes())
    if (
        study["version"] != "sectors-v1"
        or study["choices"] != choices
        or study["test"] != digest(a.TEST)
        or study["menus"] != panel.MENUS
        or study["fit"] != digest(a.FIT)
        or study["training"] != digest(a.TRAIN)
        or study["protocol"] != a.CONFIG
    ):
        raise ValueError("Different trial submission")
    fixed = panel.checked(SELECTION)
    return (
        cfg,
        fixed,
        dict(
            version="sector-flex-v1",
            specification=key,
            selection=SELECTION,
            choices=choices,
            springs=report,
            solver=probe.evidence(),
            script=digest(Path(__file__)),
        ),
    )


def jobs(fixed):
    menus = {v["id"]: v for v in a.menus("test")}
    for q in fixed["items"]:
        r = menus[q["id"]]
        for arm in panel.ARMS:
            key = q["id"] + "." + arm
            yield key, r, q, arm


def label(p):
    return dict(entries=len(p), digest=hashlib.sha256(panel.data.c.encode(p)).hexdigest())


def experiment(root, library, repeat, job):
    uid, menu, q, arm = job
    folder = root / uid
    if folder.is_symlink() or repeat and not folder.is_dir():
        raise ValueError("Expected the state directory")
    folder.mkdir(mode=0o700, exist_ok=True)
    part = panel.rotor(menu, arm)
    item = dict(id=q["id"], arm=arm, carbon_sha256=q["shapes"][arm], pair_mDa=menu["pair_mDa"])
    try:
        measured = probe.measure(library, part, q["arcs"], folder, repeat=repeat)
    except ValueError as err:
        if str(err) not in FAILURES:
            raise
        # Preserve the identity of a failed attempt without including local engine output.
        if any(not p.is_file() or p.is_symlink() for p in folder.iterdir()):
            raise ValueError("Unexpected file in partial run") from err
        partial = {p.name: digest(p) for p in sorted(folder.iterdir())}
        item.update(measurement=None, failure=str(err), partial=partial)
    else:
        probe.audit(library, part, q["arcs"], folder, measured, physics=False)
        item.update(measurement=measured, failure=None)
    path = root / (uid + ".json")
    if repeat and not path.is_file():
        raise ValueError("Missing trial")
    probe.rig.save(path, panel.data.c.encode(item))
    return digest(path)


def attempt(args):
    return experiment(*args)


def new_or_repeat(args):
    p = args.root
    if (
        p.is_symlink()
        or args.verify
        and not p.is_dir()
        or not 1 <= args.workers <= 8
        or args.reserve_gb < 1
        or not math.isfinite(args.reserve_gb)
    ):
        raise ValueError("Use a dedicated directory, bounded worker pool and positive reserve")
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not os.access(p, os.W_OK) or shutil.disk_usage(p).free < args.reserve_gb * 1e9 + 240_000_000:
        raise ValueError("Insufficient space for states")
    marker = p / "REPEATED.json"
    if marker.is_symlink() or marker.exists() and not args.verify:
        raise ValueError("Already measured and repeated")
    return marker


def run(args):
    if digest(args.library) != probe.original.LIBRARY:
        raise ValueError("Wrong force library")
    _, fixed, header = conditions(args.specification, args.choices, args.springs)
    marker = new_or_repeat(args)
    contract = args.root / "INPUTS.json"
    if args.verify and not contract.is_file():
        raise ValueError("Missing measurements")
    probe.rig.save(contract, panel.data.c.encode(header))
    tasks = list(jobs(fixed))
    if len(tasks) != 42 or len({j[0] for j in tasks}) != 42:
        raise ValueError("Unexpected number of systems")
    params = [(args.root, args.library, args.verify, t) for t in tasks]
    keys = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as executor:
        for t, sha in zip(tasks, executor.map(attempt, params), strict=True):
            keys[t[0]] = sha
            print(
                "verified" if args.verify else "recorded", len(keys), "of", len(tasks), flush=True
            )
    file = args.root / "PASS.json"
    if args.verify and not file.is_file():
        raise ValueError("No complete first pass")
    probe.rig.save(file, panel.data.c.encode(keys))
    if args.verify:
        probe.rig.save(marker, panel.data.c.encode(label(keys)))
    return label(keys)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=FOLDER)
    p.add_argument("--specification", required=True)
    p.add_argument("--choices", required=True)
    p.add_argument("--springs", required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    print(run(p.parse_args()))


if __name__ == "__main__":
    main()
