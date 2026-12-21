"""Read numerical data from the pinned archives without extracting executable content."""

from __future__ import annotations

import gzip
import io
import json
import lzma
import re
import tarfile
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
import pyarrow as pa

from .grids import HARTREE_EV, probe
from .records import NUMBERS, formula, normalized, selected

MIB = 2**20
MAX_MEMBER = 128 * MIB
MAX_INNER = 192 * MIB
VALENCE = {1: 1, 6: 4, 7: 5, 8: 6, 9: 7}
PHONONS = pa.schema(
    {
        "source": pa.string(),
        "object": pa.string(),
        "system": pa.string(),
        "formula": pa.string(),
        "nsites": pa.int32(),
        "nsites_supercell": pa.int32(),
        "min_frequency_thz": pa.float64(),
        "max_frequency_thz": pa.float64(),
        "has_imaginary_modes": pa.bool_(),
        "predicted_phonon_stable": pa.bool_(),
        "phonon_stability_class": pa.string(),
        "positivity_threshold_thz": pa.float64(),
        "pheasy_fit_relative_error": pa.float64(),
    }
)


def members(path, suffixes, *, prefix):
    """Allow an unfinished last member only for an explicit byte-range fixture."""
    try:
        with ExitStack() as stack:
            file = stack.enter_context(path.open("rb"))
            if file.peek(2)[:2] == b"\x1f\x8b":
                file = stack.enter_context(gzip.GzipFile(fileobj=file))
            archive = stack.enter_context(tarfile.open(fileobj=file, mode="r|", bufsize=256 * 1024))
            for info in archive:
                archive.members.clear()
                if not info.isfile() or not info.name.endswith(suffixes):
                    continue
                if not 0 < info.size <= MAX_MEMBER:
                    raise ValueError(f"Unexpected archive member size in {info.name}")
                with archive.extractfile(info) as src:
                    data = src.read(info.size)
                if len(data) != info.size:
                    raise EOFError("Truncated tar member")
                yield info.name, data
    except (EOFError, tarfile.ReadError):
        if not prefix:
            raise


def _gunzip(body):
    with gzip.GzipFile(fileobj=io.BytesIO(body)) as f:
        raw = f.read(MAX_INNER + 1)
    if len(raw) > MAX_INNER:
        raise ValueError("Inflated gzip too large")
    return raw


def _unxz(body):
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=MAX_MEMBER)
    raw = decoder.decompress(body, max_length=MAX_INNER + 1)
    if len(raw) > MAX_INNER or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid XZ member or size limit exceeded")
    return raw


def batch_of(shard, rows, stats):
    return normalized(
        shard,
        [idx for idx, _ in rows],
        {field: [r[field] for _, r in rows] for field in rows[0][1]},
        stats,
    )


def _booleans(words):
    return [{"T": True, "F": False}[s] for s in words]


_EXTXYZ = re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')
MP_LAYOUT = "species:S:1:pos:R:3:REF_forces:R:3"
OC_LAYOUT = "species:S:1:pos:R:3:move_mask:L:1:tags:I:1:forces:R:3"


def extxyz(text, series, step, *, mp):
    lines = text.decode("ascii").strip().splitlines()
    n = int(lines[0])
    if not 1 <= n <= 100_000 or len(lines) != n + 2:
        raise ValueError("Bad extxyz row count")
    info = {key: val or single for key, val, single in _EXTXYZ.findall(lines[1])}
    layout = MP_LAYOUT if mp else OC_LAYOUT
    if info["Properties"] != layout:
        raise ValueError(f"Unexpected extxyz layout {info['Properties']}")
    atoms = [line.split() for line in lines[2:]]
    if any(len(atom) != (7 if mp else 9) for atom in atoms):
        raise ValueError("Malformed extxyz site")
    z = [NUMBERS[atom[0]] for atom in atoms]
    row = dict(
        series=series,
        step=step,
        configuration=f"{series}/{step}",
        method="RPBE",
        software="VASP",
        formula=formula(z),
        atomic_numbers=z,
        positions_angstrom=[[float(x) for x in atom[1:4]] for atom in atoms],
        cell_angstrom=np.asarray(info["Lattice"].split(), dtype=float).reshape(3, 3).tolist(),
        pbc=_booleans(info["pbc"].split()),
        energy_ev=float(info["REF_energy" if mp else "energy"]),
        forces_ev_a=[[float(x) for x in atom[-3:]] for atom in atoms],
    )
    if mp:
        if info["mp_id"] != series:
            raise ValueError("Mismatched MP ID and folder")
        if info["converged"] != "T":
            return None
        xx, yy, zz, yz, xz, xy = map(float, info["REF_stress"].split())
        row.update(
            configuration=series + "/" + info["folder"],
            method=info["functional"] + ("+U" if info.get("LDAU") == "T" else ""),
            stress_native=[[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]],
            stress_convention="MP REF_stress, assumed ASE Voigt order",
        )
    else:
        row.update(
            movable=_booleans(atom[4] for atom in atoms), site_tags=[int(atom[5]) for atom in atoms]
        )
    return row


def intervals(body):
    """Locate atom blocks by their headers. Validate selected counts in extxyz()."""
    start = 0
    marker = body.find(b"\nLattice=")
    if not 0 < marker < 12:
        raise ValueError("Missing extxyz header")
    while True:
        marker = body.find(b"\nLattice=", marker + 9)
        if marker == -1:
            yield start, len(body)
            return
        stop = body.rfind(b"\n", max(0, marker - 14), marker) + 1
        if stop <= start:
            raise ValueError("Bad extxyz frame boundary")
        yield start, stop
        start = stop


def phonon_frames(shard, path, stats, signals, *, prefix):
    suffixes = ("/05_supercell_static/supercells.extxyz.gz", "/06_harmonic_phonons/summary.json.gz")
    found = set()
    labeled = set()
    ordinal = 0
    for name, data in members(path, suffixes, prefix=prefix):
        system = name.split("/")[-3]
        if not re.fullmatch(r"mp-[0-9]+", system):
            raise ValueError(f"Bad MP ID {system}")
        body = _gunzip(data)
        if name.endswith(suffixes[1]):
            item = json.loads(body)
            if system != item["mp_id"] or system in labeled:
                raise ValueError(f"MP summary mismatch {name}")
            labeled.add(system)
            summary = {key: item.get(key) for key in PHONONS.names}
            summary.update(
                source=shard.source.id,
                object=shard.path,
                system=system,
                formula=item["formula_pretty"],
                min_frequency_thz=item["min_frequency"],
                max_frequency_thz=item["max_frequency"],
            )
            signals.append(summary)
            continue
        if system in found:
            raise ValueError(f"Duplicate supercells {system}")
        found.add(system)
        for j, (a, b) in enumerate(intervals(body)):
            row = extxyz(body[a:b], system, j, mp=True)
            stats["examined"] += 1
            if row is None:
                stats["rejected"] += 1
            else:
                yield ordinal, row
            ordinal += 1
    # Some deposits (e.g. mp-1432) contain harmonic results without a set of
    # static displacements. Preserve both tables and report the unmatched keys.
    # Only an inner join on the verified MP identifier can produce a mode label.
    if not prefix:
        stats["mp_structures_only"] += len(found - labeled)
        stats["mp_summaries_only"] += len(labeled - found)
        stats["mp_matched"] += len(found & labeled)


def qm9_frame(shard, system, ordinal, files, stats, signals):
    lines = files["centered.xyz"].decode("ascii").splitlines()
    if int(lines[0]) != len(lines) - 2 or not 1 <= len(lines) - 2 <= 100:
        raise ValueError("Bad QM9 structure")
    atoms = [line.split() for line in lines[2:]]
    z = [NUMBERS[a[0]] for a in atoms]
    valence = sum(VALENCE[n] for n in z)
    pos = np.array([a[1:] for a in atoms], dtype=float).reshape(len(z), 3)
    box = np.array(files["box.dat"].split(), dtype=float).reshape(3, 3)
    shape = tuple(map(int, files["grid_sizes_22.dat"].split()))
    energy = float(files["energy_22.dat"]) * HARTREE_EV
    body = files["rho_22.npy"]
    with io.BytesIO(body) as buffer:
        # Check the header prior to any allocation controlled by the input shape.
        if np.lib.format.read_magic(buffer) != (1, 0):
            raise ValueError("Unexpected density array format")
        dims, _, dtype = np.lib.format.read_array_header_1_0(buffer)
        if len(dims) != 1 or dtype != np.dtype("<f8") or dims[0] * 8 != len(body) - buffer.tell():
            raise ValueError("Bad density array")
        rho = np.frombuffer(body, dtype=dtype, offset=buffer.tell())
    p = probe(rho, shape, box, pos, chgcar=False)
    if not np.isfinite(energy) or abs(p["integral_e"] - valence) > 0.05:
        raise ValueError(
            f"Unexpected valence or energy in {system}: {p['integral_e']}, expected {valence}"
        )
    signals.append(
        dict(
            source=shard.source.id,
            object=shard.path,
            source_row=ordinal,
            system=system,
            nominal_valence_e=valence,
            **p,
        )
    )
    stats["charge_grid_points"] += rho.size
    return dict(
        configuration=system,
        series=system,
        method="PBE/TZV2P/400Ry",
        software="PySCF",
        formula=formula(z),
        atomic_numbers=z,
        positions_angstrom=pos.tolist(),
        cell_angstrom=box.tolist(),
        pbc=[False] * 3,
        energy_ev=energy,
    )


def qm9_frames(shard, path, stats, signals, *, prefix):
    fields = ("centered.xyz", "energy_22.dat", "grid_sizes_22.dat", "box.dat", "rho_22.npy")
    pending = {}
    done = set()
    for name, data in members(path, fields, prefix=prefix):
        system, key = name.split("/")[-2:]
        if not re.fullmatch(r"dsgdb9nsd_[0-9]+", system) or key not in fields:
            raise ValueError(f"Bad QM9 path {name}")
        group = pending.setdefault(system, {})
        if system in done or key in group or len(pending) > 8:
            raise ValueError("Unmatched or duplicate QM9 files")
        group[key] = data
        if len(group) == len(fields):
            i = len(done)
            done.add(system)
            stats["examined"] += 1
            yield i, qm9_frame(shard, system, i, pending.pop(system), stats, signals)
    if pending and not prefix:
        raise ValueError("Incomplete QM9 system")


def oc_pairs(path, prefix):
    """XZ members are arbitrarily interleaved. Match by name, never by adjacency."""
    pending = {}
    matched = set()
    for name, data in members(path, (".extxyz.xz", ".txt.xz"), prefix=prefix):
        key, kind = name.rsplit("/", 1)[-1].split(".", 1)
        if not key.isdigit() or kind not in ("extxyz.xz", "txt.xz"):
            raise ValueError(f"Bad OC20 member {name}")
        group = pending.setdefault(int(key), {})
        if len(pending) > 64 or int(key) in matched or kind in group:
            raise ValueError(f"Ambiguous OC20 member {name}")
        group[kind] = data
        if len(group) == 2:
            matched.add(int(key))
            del pending[int(key)]
            yield int(key), group["extxyz.xz"], group["txt.xz"]
    if pending and not prefix:
        raise ValueError("Missing OC20 label or geometry member")


def oc_batch(shard, block, geometry, labels, every):
    meta = _unxz(labels).decode("ascii").strip().splitlines()
    body = _unxz(geometry)
    bounds = list(intervals(body))
    n = len(bounds)
    if not 0 < n < 1_000_000 or len(meta) != n:
        raise ValueError(f"Inconsistent OC20 metadata in block {block}")
    # Stable under reordering the enclosing tar. OC20 is uniformly sampled.
    ordinal = block * 1_000_000 + np.arange(n, dtype=np.int64)
    keep = selected(ordinal, int(shard.token[:16], 16), every)
    stats = Counter(examined=n, sampled_out=n - int(keep.sum()), xz_blocks=1)
    rows = []
    for i in np.flatnonzero(keep):
        a, b = bounds[i]
        sid, frame, _reference = meta[i].split(",")
        if not frame.startswith("frame") or not sid:
            raise ValueError(f"Missing OC20 trajectory in {block}")
        row = extxyz(body[a:b], sid, int(frame[5:]), mp=False)
        row["configuration"] = f"{shard.source.id}/{block}/{i}"
        rows.append((ordinal[i], row))
    return (batch_of(shard, rows, stats) if rows else None), stats


def oc_frames(shard, path, stats, *, prefix, every, workers):
    # Bound the number of outstanding compressed blocks and preserve input order.
    pending = deque()

    def collect():
        batch, counters = pending.popleft().result()
        stats.update(counters)
        if batch is not None:
            yield batch

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for block, geo, meta in oc_pairs(path, prefix):
            pending.append(pool.submit(oc_batch, shard, block, geo, meta, every))
            if len(pending) >= 2 * workers:
                yield from collect()
        while pending:
            yield from collect()


def archive_frames(shard, path, stats, signals, *, every, batch_size, workers=1):
    prefix = path.stat().st_size < shard.size
    if shard.source.reader == "oc20":
        yield from oc_frames(shard, path, stats, prefix=prefix, every=every, workers=workers)
        return
    reader = {"phonon": phonon_frames, "qm9": qm9_frames}[shard.source.reader]
    rows = []
    for entry in reader(shard, path, stats, signals, prefix=prefix):
        rows.append(entry)
        if len(rows) >= min(batch_size, 512):
            batch = batch_of(shard, rows, stats)
            if batch is not None:
                yield batch
            rows = []
    if rows:
        batch = batch_of(shard, rows, stats)
        if batch is not None:
            yield batch
