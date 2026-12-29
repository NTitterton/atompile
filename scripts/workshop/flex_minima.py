"""Finish the stalled H16 reference with the same metric as the second run.

This is a post-calibration diagnostic on the reference only. Neither path
touches the Sectors evaluation drawings or changes their measurement rules.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest

if __package__:
    from . import sector_flex as lab
else:
    import sector_flex as lab

p = lab.probe
base = p.original
SPEC = "3c77e2d4a4d52d2739e4e57e8c788fcc61c5498872781c82e3a79c5e402c4036"
FIRST = "ec3b25cdc957f021e8201c5819dc77b2a3f2086cb4d693f61d152ddcd5fc91ed"
REPORT = Path("reports/sector-minima.json")


def distances(z, x, y):
    """Differences for matching site IDs, with no rotation or relabelling."""
    if (
        z.ndim != 1
        or x.shape != y.shape
        or x.shape != (len(z), 3)
        or not np.isin(z, [1, 6]).all()
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected matching H and C positions")
    d = np.linalg.norm(y - x, axis=1)
    result = {}
    for symbol, number in (("H", 1), ("C", 6)):
        ix = np.flatnonzero(z == number)
        if not len(ix):
            raise ValueError("Expected both elements")
        peak = int(ix[np.argmax(d[ix])])
        result[symbol] = dict(
            sites=len(ix),
            largest=peak,
            maximum_A=float(d[peak]),
            rms_A=float(np.sqrt(np.mean(d[ix] ** 2))),
            over_01=int((d[ix] > 0.1).sum()),
            over_05=int((d[ix] > 0.5).sum()),
            over_1=int((d[ix] > 1).sum()),
            direct_A=x[peak].tolist(),
            restarted_A=y[peak].tolist(),
        )
    return result


def restart(library, folder, rotor, first, repeat):
    """Assign zero to the *finished* unloaded state before applying any torque."""
    if folder.is_symlink() or (repeat and not folder.is_dir()):
        raise ValueError("Unexpected state directory")
    folder.mkdir(mode=0o700, exist_ok=True)
    frame = p.model.Fixture.build(rotor, 0)
    sim = p.rig.Simulator.local()
    before, point = base.reading(
        sim, library, frame, frame.metric(), None, 0, folder.parent / "unfinished.bin", repeat
    )
    if point != first:
        raise ValueError("Cannot reproduce the original stalled measurement")
    metric = p.scale.metric(frame)
    print("stalled state reproduced", flush=True)
    fixed, zero = base.reading(sim, library, frame, metric, before, 0, folder / "zero.bin", repeat)
    # The stored departure and shift in this call refer to the stalled input.
    # Preserve them separately and set the reference origins as in a direct run.
    offset = dict(
        shift=zero["shift"],
        maximum_A=zero["max_departure_A"],
        drop_eV=point["energy_eV"] - zero["energy_eV"],
    )
    zero.update(shift=0.0, max_departure_A=0.0)
    rows = []
    for load in lab.score.LOADS[1:]:
        _, reading = base.reading(
            sim, library, frame, metric, fixed, load, folder / f"0.{load}.bin", repeat
        )
        rows.append(reading)
        print("restart", load, flush=True)
    data = dict(
        count=len(frame.z), zero=zero, arcs={"0": dict(load=p.panel.common(frame), rows=rows)}
    )
    return data, offset


def slopes(data, limits):
    return lab.score.stiffness([data["zero"], *data["arcs"]["0"]["rows"]], limits)


def contrast(a, b, limits):
    direct = slopes(a, limits)
    new = slopes(b, limits)
    ratio = None
    if direct["status"] == new["status"] == "resolved":
        ratio = {
            str(t): 1e6
            * (new["pairs"][str(t)]["secant_pN_nm"] / direct["pairs"][str(t)]["secant_pN_nm"] - 1)
            for t in lab.score.LEVELS
        }
    return dict(
        direct=direct,
        restarted=new,
        change_ppm=ratio,
        energy_change_eV=b["zero"]["energy_eV"] - a["zero"]["energy_eV"],
    )


def run(library, root, repeat):
    if digest(library) != base.LIBRARY or digest(base.REFERENCE) != FIRST:
        raise ValueError("Different library or calibration")
    cfg = lab.settings(SPEC)
    _, body = p.panel.data.c.stock()
    rotor = body.base
    first = json.loads(base.REFERENCE.read_bytes())["reference"]
    ref = json.loads(p.REFERENCE.read_bytes())
    if root.is_symlink() or repeat and not root.is_dir():
        raise ValueError("Unexpected root")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    direct = root / "direct"
    other = root / "restarted"
    if direct.is_symlink() or repeat and not direct.is_dir():
        raise ValueError("Unexpected direct states")
    direct.mkdir(mode=0o700, exist_ok=True)
    a = p.measure(library, rotor, [0], direct, repeat=repeat)
    if a != ref["reference"] or p.audit(library, rotor, [0], direct, a) != ref["audit"]:
        raise ValueError("Different direct states")
    b, offset = restart(library, other, rotor, first["zero"], repeat)
    proof = p.audit(library, rotor, [0], other, b)

    def xyz(folder, key):
        return p.positions(folder, "zero.bin", key["zero"], key["count"])[:, :3]

    return dict(
        version="reference-restart-v1",
        specification=SPEC,
        initial=FIRST,
        control=cfg["calibration"],
        script=digest(Path(__file__)),
        unloaded_finish=offset,
        comparison=contrast(a, b, cfg["limits"]),
        displacement=distances(rotor.atoms.numbers, xyz(direct, a), xyz(other, b)),
        restart=b,
        audit=proof,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPORT)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--record", action="store_true")
    choice.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if a.out.is_symlink() or a.out.exists() == a.record:
        parser.error("Verify existing reports and write only to new paths")
    data = run(a.library, a.root, a.verify)
    p.rig.save(a.out, (json.dumps(data, allow_nan=False, indent=2) + "\n").encode())
    print(a.out, digest(a.out))


if __name__ == "__main__":
    main()
