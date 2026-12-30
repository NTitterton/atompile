"""Record the undeformed eight-channel fields for arbitrary indexed tooth choices."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atompile.fetch import digest

from . import tooth_motion as motion
from . import tooth_scan as static
from .tooth_scan import write_once

p, t, f = motion.p, static.t, motion.f
RULES = Path("configs/indexed-motion.json")
PIN = "da5dde9b6afc7446d79909cd2ba114f872fd87a7789e5d4229a36db088fe298f"
REPORT = Path("reports/indexed-fields.json")
ROOT = Path("runs/indexed-motion")
Q = 256
LAGS = 701
SLAB = 64
WIDTH = 8
BLOCKS = 16 * Q // SLAB
FILES = ("base", "address", "patch")
MAX = 75_000_000
TOTAL = MAX * BLOCKS


def spec():
    cfg = json.loads(RULES.read_bytes())
    if (
        RULES.is_symlink()
        or digest(RULES) != PIN
        or cfg["patterns"] != motion.q.PICK
        or cfg["comparison"] != digest(motion.RESULTS)
        or cfg["launches"] != digest(motion.REPORT)
        or cfg["fixed"] != t.PIN
        or cfg["turns"] != 16
        or cfg["per_pitch"] != Q
        or cfg["slab"] != SLAB
        or cfg["lag_milli"] != [-350, 350]
        or len(t.lag_grid()) != LAGS
    ):
        raise ValueError("Unexpected field inputs")
    return cfg


def provenance():
    cfg = spec()
    _, base = motion.identity(True)
    if cfg["kernels"] != base["kernels"] or cfg["control"] != [
        k for k in base["names"] if k != p.ORIGINAL
    ]:
        raise ValueError("Wrong earlier controls or kernel")
    return dict(
        version="indexed-fields-1",
        rules=PIN,
        protocol=base,
        code=digest(Path(__file__)),
        shape=[Q * 16, LAGS, WIDTH],
    )


def valid(index):
    if type(index) is not int or not 0 <= index < BLOCKS:
        raise ValueError("Unknown angle block")


@lru_cache(maxsize=1)
def meshes():
    return t.split_mesh(p.partition())


def layer(i, reverse):
    if type(i) is not int or not 0 <= i < 16 * Q or type(reverse) is not bool:
        raise ValueError("Invalid angle")
    step = -1 if reverse else 1
    shared, terms = t.components(meshes(), i / Q, t.lag_grid()[::step])
    locs = []
    values = []
    for digit, field in sorted(terms.items()):
        part = field[:, ::step, :]
        on = np.any(part[:, :, 7] != 1000, axis=0)
        silent = part[:, ~on]
        if np.any(silent[:, :, :6]) or np.any(silent[:, :, 6:] != 1000):
            raise ValueError("Lost a patch channel")
        j = np.flatnonzero(on)
        if len(j):
            locs.append(np.column_stack((np.full_like(j, i % SLAB), np.full_like(j, digit), j)))
            values.append(part[:, on, :].transpose(1, 0, 2))
    return (
        shared[::step],
        np.vstack(locs).astype("<i4") if locs else np.empty((0, 3), "<i4"),
        np.concatenate(values) if values else np.empty((0, 4, WIDTH)),
    )


def validate(arrays):
    base, loc, patch = arrays
    if (
        base.shape != (SLAB, LAGS, WIDTH)
        or base.dtype != np.dtype("<f8")
        or loc.shape != (len(loc), 3)
        or loc.dtype != np.dtype("<i4")
        or len(loc) > 5 * SLAB * LAGS
        or patch.shape != (len(loc), 4, WIDTH)
        or patch.dtype != base.dtype
        or any(not x.flags.c_contiguous for x in arrays)
        or not np.isfinite(base).all()
        or not np.isfinite(patch).all()
        or (loc < 0).any()
        or (loc >= [SLAB, 16, LAGS]).any()
        or np.any(base[:, :, 6:] < 0)
        or np.any(patch[:, :, 6:] < 0)
    ):
        raise ValueError("Corrupt field block")
    if len(loc):
        code = (loc[:, 0] * 16 + loc[:, 1]) * LAGS + loc[:, 2]
        if np.any(np.diff(code) <= 0) or not np.all(np.any(patch[:, :, 7] != 1000, axis=1)):
            raise ValueError("Duplicate, misplaced or empty patch")


def block(index, reverse):
    valid(index)
    step = -1 if reverse else 1
    data = [layer(index * SLAB + i, reverse) for i in range(SLAB)[::step]][::step]
    base, slots, values = zip(*data, strict=True)
    arrays = (np.stack(base), np.concatenate(slots), np.concatenate(values))
    validate(arrays)
    return arrays


def assemble(arrays, i, name):
    if type(i) is not int or not 0 <= i < SLAB:
        raise ValueError("Wrong row")
    p.number(name)
    base, loc, patch = arrays
    fields = base[i].copy()
    a = np.searchsorted(loc[:, 0], [i, i + 1])
    indices = range(int(a[0]), int(a[1]))
    for h in indices:
        _, tooth, j = loc[h]
        y = patch[h, int(name[tooth])]
        fields[j, :6] += y[:6]
        fields[j, 6:] = np.minimum(fields[j, 6:], y[6:])
    return fields


def check_row(index, arrays, name):
    valid(index)
    slot = (29 * index + 7) % SLAB
    turn = (index * SLAB + slot) / Q
    mesh, _ = p.assembly(name)
    expected = mesh.contacts(t.coordinates(mesh, turn, t.lag_grid()))
    actual = assemble(arrays, slot, name)
    # The summation order differs across the two inventories.
    error = np.max(np.abs(actual - expected) / (1 + np.abs(expected)), axis=0)
    if np.max(error) > 1e-8:
        raise ValueError("Contact fields disagree with full reconstruction")
    return dict(word=name, angle=index * SLAB + slot, maximum_scaled_error=error.tolist())


def folder(root, index):
    valid(index)
    return root / f"{index:02d}"


def files(folder):
    return [folder / (key + ".npy") for key in FILES]


def read(root, index, note, *, verify=True):
    directory = folder(root, index)
    paths = files(directory)
    if (
        root.is_symlink()
        or directory.is_symlink()
        or note["index"] != index
        or {x.name for x in directory.iterdir()} != {*(p.name for p in paths), "receipt.json"}
        or any(
            x.is_symlink() or not x.is_file() or x.stat().st_size > MAX for x in directory.iterdir()
        )
        or json.loads((directory / "receipt.json").read_bytes()) != note
        or verify
        and [digest(p) for p in paths] != note["sha256"]
    ):
        raise ValueError("Changed coarse fields")
    arrays = tuple(np.load(path, mmap_mode="r", allow_pickle=False) for path in paths)
    if verify:
        validate(arrays)
        if (
            len(arrays[1]) != note["patches"]
            or sum(p.stat().st_size for p in paths) != note["bytes"]
        ):
            raise ValueError("Wrong site count or byte length")
    return arrays


def job(item):
    index, root, reverse, reserve, name = item
    dest = folder(root, index)
    if dest.is_symlink() or reverse and not dest.is_dir():
        raise ValueError("Missing reference block")
    arrays = block(index, reverse)
    validation = check_row(index, arrays, name)
    f.budget(root, reserve, MAX)
    with TemporaryDirectory(dir=root, prefix=".measuring-") as scratch:
        out = Path(scratch) / "data"
        out.mkdir(mode=0o700)
        paths = files(out)
        for path, value in zip(paths, arrays, strict=True):
            np.save(path, value, allow_pickle=False)
        size = sum(path.stat().st_size for path in paths)
        if size > MAX:
            raise ValueError("Field exceeds storage bound")
        note = dict(
            index=index,
            bytes=size,
            sha256=[digest(x) for x in paths],
            patches=len(arrays[1]),
            check=validation,
        )
        write_once(out / "receipt.json", motion.c.encode(note), False)
        if not dest.exists() and not reverse:
            out.rename(dest)
    read(root, index, note)
    return note


def ledger(root, proof):
    if root.is_symlink() or {x.name for x in root.iterdir()} != {
        f"{i:02d}" for i in range(BLOCKS)
    } | {"inputs.json", "first.json", "second.json"}:
        raise ValueError("Unexpected field inventory")
    write_once(root / "inputs.json", motion.c.encode(proof), True)
    file = root / "first.json"
    if file.is_symlink() or not file.is_file() or file.stat().st_size > 300_000:
        raise ValueError("Wrong receipt")
    items = json.loads(file.read_bytes())
    if len(items) != BLOCKS:
        raise ValueError("Missing angle range")
    write_once(root / "second.json", motion.c.encode(items), True)
    words = spec()["control"]
    for i, note in enumerate(items):
        data = read(root, i, note)
        if check_row(i, data, words[i % len(words)]) != note["check"]:
            raise ValueError("Different fully rebuilt contact row")
    return dict(
        **proof,
        blocks=items,
        bytes=sum(x["bytes"] for x in items),
        patches=sum(x["patches"] for x in items),
        checked=LAGS * BLOCKS,
        maximum_scaled_error=np.max(
            [v["check"]["maximum_scaled_error"] for v in items], axis=0
        ).tolist(),
    )


def measure(root, workers, reverse, reserve):
    proof = provenance()
    if (
        root.is_symlink()
        or reverse
        and not root.is_dir()
        or type(workers) is not int
        or not 1 <= workers <= 6
    ):
        raise ValueError("Invalid output or workers")
    root.mkdir(exist_ok=True, mode=0o700)
    f.budget(root, reserve, MAX * workers if reverse else TOTAL)
    write_once(root / "inputs.json", motion.c.encode(proof), reverse)
    words = spec()["control"]
    jobs = [
        (i, root, reverse, reserve, words[i % len(words)])
        for i in range(BLOCKS)[:: -1 if reverse else 1]
    ]
    notes = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for row in pool.map(job, jobs):
            notes.append(row)
            print(
                "repeat" if reverse else "measure",
                len(notes),
                BLOCKS,
                row["index"],
                row["bytes"],
                flush=True,
            )
    payload = motion.c.encode(sorted(notes, key=lambda x: x["index"]))
    write_once(root / "first.json", payload, reverse)
    if reverse:
        write_once(root / "second.json", payload, False)


def load(pin, root, *, verify=True):
    proof = provenance()
    doc = motion.m.s.read(REPORT)
    if (
        REPORT.is_symlink()
        or digest(REPORT) != pin
        or any(doc[k] != v for k, v in proof.items())
        or len(doc["blocks"]) != BLOCKS
    ):
        raise ValueError("Different motion table")
    return tuple(read(root, i, row, verify=verify) for i, row in enumerate(doc["blocks"]))
