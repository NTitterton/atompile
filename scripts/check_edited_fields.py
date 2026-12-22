"""Recover the scan arrays, verify every address and test contacts via SciPy neighbor lists."""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import edited_fields_package as package
import joint_forecast as forecast
import joint_records as rec
import joint_scans as scans
import numpy as np
import pyarrow as pa

from atompile import rotors
from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.snapshot import Snapshot
from nanollm.gears import edited_fields as fields
from nanollm.gears import joint, surface
from nanollm.gears import joint_motion as jm

OUT = Path("reports/edited-fields-audit.json")
MOMENT_TOLERANCE = 2e-6
SAMPLE_TOLERANCE = 1e-5


def drawings(db):
    """Cross-check stored geometry against the CAD and recipes, including cap attachments."""
    for key, ref in fields.geometry().items():
        t = fields.small(db, key)
        if key == "sites":
            xyz = list("xyz")
            for name in xyz:
                if not np.allclose(t[name].to_numpy(), ref[name].to_numpy(), atol=1e-10, rtol=0):
                    raise ValueError("Different atomic coordinates")
            t, ref = t.drop(xyz), ref.drop(xyz)
        if not t.equals(ref):
            raise ValueError(f"Different drawing data for {key}")
    bank = fields.Drawings(db)
    if len(bank.rotors) != 16:
        raise ValueError("Incomplete drawing set")
    return bank


def estimates(db):
    """Group by program without changing the order of the 15,180 motions within one grid."""
    groups = {}
    for split in dict.fromkeys(fields.SPLIT):
        t = pa.Table.from_batches(list(db.batches("estimates", split, batch_size=jm.ROWS)))
        order = [i for i, s in enumerate(fields.SPLIT) if s == split]
        if len(t) != len(order) * jm.ROWS:
            raise ValueError("Incomplete forecast split")
        for i, m in enumerate(order):
            groups[m] = t.slice(i * jm.ROWS, jm.ROWS)
    data = jm.Bank.decode(pa.concat_tables([groups[i] for i in range(joint.N)]))
    ref = forecast.check_receipt(jm.TABLE, forecast.FORECAST)
    if not np.array_equal(data.data, ref.data):
        raise ValueError("Different forecast readings")
    return jm.ta.array_key(data.data)


def independent(mesh, span, pose):
    """Rebuild pair interactions using stored atoms, not the compiled contact kernel."""
    a, b = mesh.place(pose)
    net = rotors.contacts(a, b)
    i, j = net["contact_index"].T
    j = j - len(a)
    fx, fy, _ = force = net["force_on_follower_ev_a"].T
    ta = (a.xyz[i, 1] * fx - a.xyz[i, 0] * fy).sum()
    tb = ((b.xyz[j, 0] - span) * fy - b.xyz[j, 1] * fx).sum()
    r = net["distance_angstrom"]
    return np.array(
        [
            net["energy_ev"].sum(),
            *force.sum(1),
            ta,
            tb,
            r.min(initial=1000.0),
            (r / net["sigma_angstrom"]).min(initial=1000.0),
        ]
    )


def sample(key, z, mesh):
    """Check two corners and one deterministic interior point in every slab."""
    m, k, i = key
    d = 77.6 + 0.25 * i
    indices = [
        (0, 0, 0),
        (12, 191, 48),
        (1 + (i + k + m) % 11, 1 + (13 * i + 7 * m + k) % 190, 1 + (19 * i + m + k) % 47),
    ]
    for j, turn, h in indices:
        alpha = turn / 12 * 2 * np.pi / 8
        beta = np.pi + (0.5 - turn / 12 + k + (h - 24) * 0.015) * 2 * np.pi / 16
        ref = independent(mesh, d, (alpha, beta, d, j - 6))
        if not np.allclose(z[j, turn, h], ref, rtol=SAMPLE_TOLERANCE, atol=SAMPLE_TOLERANCE):
            raise ValueError(f"Contact disagreement at {key} {j, turn, h}")
    return len(indices)


def recover_slab(folder, key, z, expected, token):
    """Rebuild the array container including its header. Check the original file hash."""
    buffer = io.BytesIO()
    np.save(buffer, z, allow_pickle=False)
    data = buffer.getvalue()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Different scan bytes at {key}")
    if folder is not None:
        stem = scans.basename(key)
        with (folder / (stem + ".npy")).open("xb") as stream:
            stream.write(data)
        atomic_json(folder / (stem + ".json"), dict(slot=list(key), context=token, file=expected))
        scans.slab(folder, key, None, token, False)
    return len(data)


def poses(db, bank, folder):
    book = rec.load(scans.REPORT)
    token = scans.fingerprint(book["plan"])
    if book["content"] != scans.fingerprint(book["files"]):
        raise ValueError("Inconsistent original scan hashes")
    if folder is not None:
        atomic_json(folder / "run.json", book["plan"])
        scans.verified(folder)
    seen = set()
    peak = 0.0
    count = checked = clipped = absent = size = 0
    contacts = [0] * joint.N
    for key, z in fields.slabs(db):
        m, k, i = key
        name = scans.basename(key)
        if name in seen or name not in book["files"]:
            raise ValueError("Unknown or repeated field")
        seen.add(name)
        size += recover_slab(folder, key, z, book["files"][name], token)
        checked += sample(key, z, bank.mesh(m))
        peak = max(peak, fields.balance(z, 77.6 + 0.25 * i))
        if peak > MOMENT_TOLERANCE:
            raise ValueError(f"Moment does not balance at {key}")
        count += fields.SIZE
        absent += int((z[..., 6] == 1000).sum())
        clipped += int((z[..., 6] < 0.5).sum())
        contacts[m] += int((z[..., 7] < 1.0).sum())
        if k == surface.CLOCKS[-1] and i == 24:
            print("Rebuilt program", m, len(seen), flush=True)
    if seen != book["files"].keys() or count != book["poses"] or count != 137_592_000:
        raise ValueError("Incomplete contact fields")
    return dict(
        samples=count,
        slabs=len(seen),
        raw_bytes=size,
        files_digest=book["content"],
        peak_scaled_moment_residual=round(peak, 13),
        limit=MOMENT_TOLERANCE,
        recalculated=checked,
        atol=SAMPLE_TOLERANCE,
        rtol=SAMPLE_TOLERANCE,
        sub_sigma_by_program=contacts,
        below_clamp=clipped,
        empty=absent,
    )


def run(root, sha, recover=None):
    data = verify(root, sha256=sha)
    db = Snapshot(root, sha256=sha)
    if set(db.counts) != {"fields", "estimates", "programs", "sites", "bonds"}:
        raise ValueError("Different collection")
    for src in package.FILES:
        if digest(root / "provenance" / src.name) != digest(src):
            raise ValueError(f"Different source {src.name}")
    bank = drawings(db)
    estimates_key = estimates(db)
    if recover is None:
        result = poses(db, bank, None)
    else:
        if recover.exists() or recover.is_symlink():
            raise FileExistsError("Choose a new folder for the recovered scans")
        recover.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(recover.parent).free < 9_000_000_000:
            raise OSError("Need space to rebuild 4.4 GB of original measurements")
        with TemporaryDirectory(dir=recover.parent) as temp:
            folder = Path(temp) / "data"
            folder.mkdir()
            result = poses(db, bank, folder)
            if recover.exists() or recover.is_symlink():
                raise FileExistsError("Recovery folder occupied")
            folder.rename(recover)
    return dict(
        **data,
        **result,
        audit=digest(Path(__file__)),
        drawings=len(bank.rotors),
        estimates=estimates_key,
        counts=db.counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--recover", type=Path)
    args = parser.parse_args()
    report = run(args.root, args.sha256, args.recover)
    rec.ensure(args.out, report, True)
    print(report["recalculated"], report["peak_scaled_moment_residual"], digest(args.out))
