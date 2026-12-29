"""Repeat whole-pattern tables at all placements and seal the raw responses."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from atompile.fetch import digest

from . import pattern_forces as f

a, game, c = f.inputs, f.game, f.costs
LEDGER = "879b616b35d4786737635a6bbb2a2178b6fa9a36147ffd9d6da0c87d803b5f17"
DEFAULT = Path("runs/whole-pattern")


def verify_file(path, pin):
    if not pin or path.is_symlink() or not path.is_file() or digest(path) != pin:
        raise ValueError("Require the sealed file")
    return json.loads(path.read_bytes())


def processed(part, control, seal):
    f.check()
    a.restore(LEDGER)
    if part not in game.PARTS:
        raise ValueError("Invalid stage")
    check = verify_file(f.FIXED, control)
    if (
        check["source"] != f.source()
        or check["ledger"] != LEDGER
        or check["control"] != digest(f.t.SUMMARY)
        or check["original"] != {"total": 31232, "stops": 0, "different": 0, "maximum_ticks": 0}
        or check["intact"]["total"] != 512
        or check["intact"]["maximum_ticks"] > 1
    ):
        raise ValueError("Calibrate on the nominal reference first")
    if part == "test":
        proposal = verify_file(f.PICKS, seal)
        if (
            proposal["ledger"] != LEDGER
            or proposal["spec"] != a.PIN
            or proposal["questions"] != 480
            or proposal["training"] != digest(f.REPORTS["train"])
        ):
            raise ValueError("Seal predictions for all requests before measuring")
    elif seal is not None:
        raise ValueError("Use only training measurements")
    return dict(
        version="whole-pattern-grid-1",
        part=part,
        source={**f.source(), "sweeps": digest(Path(__file__))},
        ledger=LEDGER,
        control=control,
        seal=seal,
        torques=list(c.torques(part)),
    )


def load_raw(part, path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > f.CAP:
        raise ValueError("Oversized, missing or redirected table")
    raw = path.read_bytes()
    q = c.Panel.unpack(part, raw)
    if q.pack() != raw:
        raise ValueError("Unstable payload")
    return q


def file(root, i):
    return root / f"{i:03d}.bin"


def item(job):
    folder, part, i, verify, reserve = job
    path = file(folder, i)
    if verify and not path.is_file():
        raise ValueError("Missing first pass")
    a.m.f.budget(folder, reserve, f.CAP)
    start = f.measure(part, i)
    a.scan.write_once(path, start.pack(), verify)
    if load_raw(part, path).pack() != start.pack():
        raise ValueError("Changed angular grid")
    return dict(site=i, sha256=digest(path), bytes=path.stat().st_size, **start.info())


def read(root, part, metadata):
    directory = root / part
    needed = {file(directory, i).name for i in range(game.SIZE[part])} | {
        "INPUTS.json",
        "PASS.json",
        "REPEAT.json",
    }
    if (
        directory.is_symlink()
        or root.is_symlink()
        or {p.name for p in directory.iterdir()} != needed
        or any(x.is_symlink() or not x.is_file() for x in directory.iterdir())
    ):
        raise ValueError("Unexpected files in contact study")
    a.scan.write_once(directory / "INPUTS.json", a.WRITE(metadata), True)
    rows = []
    for i in range(game.SIZE[part]):
        path = file(directory, i)
        q = load_raw(part, path)
        rows.append(dict(site=i, sha256=digest(path), bytes=path.stat().st_size, **q.info()))
    for name in ("PASS", "REPEAT"):
        a.scan.write_once(directory / (name + ".json"), a.WRITE(rows), True)
    return rows


def sweep(root, part, metadata, n, reserve, verify):
    folder = root / part
    if not 1 <= n <= 16 or root.is_symlink() or folder.is_symlink():
        raise ValueError("Wrong folder or worker count")
    if not verify:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    a.m.f.budget(folder, reserve, (n if verify else game.SIZE[part]) * f.CAP)
    a.scan.write_once(folder / "INPUTS.json", a.WRITE(metadata), verify)
    jobs = [(folder, part, i, verify, reserve) for i in range(game.SIZE[part])]
    rows = []
    with ProcessPoolExecutor(max_workers=n) as pool:
        for value in pool.map(item, jobs):
            rows.append(value)
            print(
                "verified" if verify else "measured", part, len(rows), "of", len(jobs), flush=True
            )
    a.scan.write_once(folder / "PASS.json", a.WRITE(rows), verify)
    if verify:
        a.scan.write_once(folder / "REPEAT.json", a.WRITE(rows), False)
        read(root, part, metadata)


def receipt(root, part, metadata):
    rows = read(root, part, metadata)
    return dict(
        **metadata,
        rows=rows,
        readings=sum(row["readings"] for row in rows),
        size=sum(row["bytes"] for row in rows),
        clipped=sum(row["clipped"] for row in rows),
        failures={s: sum(row["stops"][s] for row in rows) for s in game.STOPS},
    )


def validate(root, part, pin):
    report = verify_file(f.REPORTS[part], pin)
    metadata = processed(part, report["control"], report["seal"])
    if receipt(root, part, metadata) != report:
        raise ValueError("Different raw contact data")
    return report


def record(path, doc, verify):
    raw = a.WRITE(doc)
    if not verify and (path.is_symlink() or path.exists()):
        raise ValueError("Use a new report")
    a.scan.write_once(path, raw, verify)
    print(path.name, digest(path), flush=True)
