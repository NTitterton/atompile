"""Read only the geometry in a pinned public CAD archive. Never execute included scripts."""

import hashlib
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REVISION = "31d160c0a70598eb1a60697d1df93352579ee3c3"
URL = f"https://codeload.github.com/mooreth/Diamond_Machine_Parts/zip/{REVISION}"
ARCHIVE_SHA256 = "95d986709f0922fb263d2bb98cfa2bf614209b392ec9ff3903290e628e20bff9"
PREFIX = f"Diamond_Machine_Parts-{REVISION}/"
BEARING = "Classic Hydrocarbon Bearing/Hydrocarbon Bearing"
ATOM = re.compile(rb"atom (\d+) \((\d+)\) \((-?\d+), (-?\d+), (-?\d+)\)")
SET = re.compile(rb"atomset \((.+?)\) \([^)]+\) (.*)")
CODES = {b"bond1": 1, b"bond2": 2, b"bondg": 3}

REFERENCE = pa.schema(
    {
        "id": pa.string(),
        "source_path": pa.string(),
        "source_sha256": pa.string(),
        "also_in": pa.list_(pa.string()),
        "n_atoms": pa.int32(),
        "n_placeholders": pa.int32(),
        "clipboard_sites_skipped": pa.int32(),
        "elements": pa.list_(pa.int8()),
        "atomic_numbers": pa.list_(pa.int8()),
        "positions_angstrom": pa.list_(pa.list_(pa.float32(), 3)),
        "chunk_names": pa.list_(pa.string()),
        "chunk": pa.list_(pa.int32()),
        "bond_index": pa.list_(pa.list_(pa.int32(), 2)),
        "bond_code": pa.list_(pa.int8()),
        "set_names": pa.list_(pa.string()),
        "set_indices": pa.list_(pa.list_(pa.int32())),
        "unusual_edge_count": pa.int32(),
    }
)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".partial")
        with urllib.request.urlopen(URL, timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if sha256(tmp) != ARCHIVE_SHA256:
            raise ValueError("Unexpected archive. Check the pinned GitHub revision and hash.")
        tmp.replace(path)
    if sha256(path) != ARCHIVE_SHA256:
        raise ValueError("Source hash mismatch. Refusing to ingest.")


def parse_mmp(blob: bytes, path: str):
    """Strict parser for the subset used here, up to the end of the main assembly."""
    main, end, clipboard = blob.partition(b"\nend1")
    if not end:
        raise ValueError("MMP has no end1")
    numbers, xyz, chunks, names = [], [], [], []
    edges, codes, set_names, indices = [], [], [], []
    for line in main.splitlines():
        if line.startswith(b"mol "):
            names.append(line.split(b"(", 1)[1].rsplit(b")", 1)[0].decode("latin1"))
        elif line.startswith(b"atom "):
            match = ATOM.match(line)
            if not match or not names:
                raise ValueError(f"Unsupported atom in {path}: {line!r}")
            idx, z, x, y, h = map(int, match.groups())
            if idx != len(numbers) + 1 or not 0 <= z <= 118:
                raise ValueError(f"Unexpected atom number in {path}")
            numbers.append(z)
            xyz.append((x, y, h))
            chunks.append(len(names) - 1)
        elif line.startswith(b"bond"):
            kind, *others = line.split()
            for other in others:
                j = int(other) - 1
                if not 0 <= j < len(numbers) - 1:
                    raise ValueError("Bond must point to an earlier atom")
                edges.append((j, len(numbers) - 1))
                codes.append(CODES[kind])
        elif line.startswith(b"atomset "):
            match = SET.fullmatch(line.strip())
            if not match:
                raise ValueError(f"Unsupported atomset in {path}")
            set_names.append(match[1].decode("latin1"))
            indices.append([int(i) - 1 for i in match[2].split()])
    if not numbers or any(not 0 <= i < len(numbers) for group in indices for i in group):
        raise ValueError("Empty assembly or dangling atomset")
    z = np.asarray(numbers, dtype="i1")
    coord = np.asarray(xyz, dtype="<i4")
    edge = np.asarray(edges, dtype="<i4").reshape(-1, 2)
    if len(np.unique(edge[:, 0].astype("i8") * len(z) + edge[:, 1])) != len(edge):
        raise ValueError("Duplicate edges")
    lengths = np.linalg.norm(coord[edge[:, 0]] - coord[edge[:, 1]], axis=1)
    unusual = ((lengths < 700) | (lengths > 2100)) & (z[edge] != 0).all(axis=1)
    # Do not collapse different connectivity or atom orderings.
    digest = hashlib.sha256(
        z.tobytes() + coord.tobytes() + edge.tobytes() + bytes(codes)
    ).hexdigest()
    return {
        "id": "moore-" + digest,
        "source_path": path,
        "source_sha256": hashlib.sha256(blob).hexdigest(),
        "also_in": [],
        "n_atoms": int(np.count_nonzero(z)),
        "n_placeholders": numbers.count(0),
        "clipboard_sites_skipped": clipboard.count(b"\natom "),
        "elements": sorted(set(numbers) - {0}),
        "atomic_numbers": numbers,
        "positions_angstrom": (coord / 1000.0).tolist(),
        "chunk_names": names,
        "chunk": chunks,
        "bond_index": edges,
        "bond_code": codes,
        "set_names": set_names,
        "set_indices": indices,
        "unusual_edge_count": int(unusual.sum()),
    }


def check_xyz(row, blob: bytes):
    lines = blob.splitlines()
    coords = np.loadtxt(lines[2:], usecols=(1, 2, 3))
    elements = [{b"C": 6, b"H": 1}[line.split()[0]] for line in lines[2:] if line.strip()]
    if (
        int(lines[0]) != row["n_atoms"]
        or elements != row["atomic_numbers"]
        or not np.allclose(coords, row["positions_angstrom"], rtol=0, atol=1e-6)
    ):
        raise ValueError("MMP and XYZ disagree for the reference bearing")


def export_reference(archive: Path, dest: Path):
    fetch(archive)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        (dest / "LICENSE-Moore.txt").write_bytes(source.read(PREFIX + "LICENSE"))
        names = sorted(n for n in source.namelist() if n.endswith(".mmp"))
        seen, aliases = {}, {}
        # Two passes keep peak memory bounded by a single assembly.
        for name in names:
            row = parse_mmp(source.read(name), name.removeprefix(PREFIX))
            if row["source_path"] == BEARING + ".mmp":
                check_xyz(row, source.read(PREFIX + BEARING + ".xyz"))
            if row["id"] in seen:
                aliases.setdefault(row["id"], []).append(row["source_path"])
            else:
                seen[row["id"]] = name
        with pq.ParquetWriter(dest / "reference.parquet", REFERENCE, compression="zstd") as writer:
            for key, name in seen.items():
                row = parse_mmp(source.read(name), name.removeprefix(PREFIX))
                row["also_in"] = aliases.get(key, [])
                writer.write_table(pa.Table.from_pylist([row], schema=REFERENCE))
    return len(seen)
