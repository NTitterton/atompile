"""Compact, reproducible observations of charge grids, independent of atom projections."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

BOHR_A = 0.529177210544
HARTREE_EV = 27.211386245981
DENSITY = pa.schema(
    {
        "source": pa.string(),
        "object": pa.string(),
        "source_row": pa.int64(),
        "system": pa.string(),
        "grid_shape": pa.list_(pa.int32()),
        "integral_e": pa.float64(),
        "nominal_valence_e": pa.int32(),
        "site_density_e_a3": pa.list_(pa.float32()),
        "pairs": pa.list_(pa.list_(pa.int32())),
        "distances_angstrom": pa.list_(pa.float32()),
        "midpoint_density_e_a3": pa.list_(pa.float32()),
    }
)


def probe(grid, shape, cell, positions, *, chgcar):
    """Trilinear interpolation on the periodic grid. Pairs lie in the given image."""
    if len(shape) != 3 or any(s < 2 for s in shape) or np.prod(shape) != grid.size:
        raise ValueError("Inconsistent density dimensions")
    if not np.isfinite(grid).all():
        raise ValueError("Non-finite charge density")
    cell = np.asarray(cell, dtype=float)
    volume = abs(np.linalg.det(cell))
    if not np.isfinite(volume) or volume < 1e-8:
        raise ValueError("Invalid density cell")
    scale = 1.0 / volume if chgcar else 1.0 / BOHR_A**3
    integral = grid.mean(dtype=np.float64) * scale * volume
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if not np.isfinite(pos).all() or not 1 <= len(pos) <= 2048:
        raise ValueError("Invalid density coordinates")
    i, j = np.triu_indices(len(pos), 1)
    distances = np.linalg.norm(pos[i] - pos[j], axis=1)
    # Bound the auxiliary view independently of grid resolution. Exclude distant pairs.
    take = np.flatnonzero(distances <= 4)
    if len(take) > 256:
        take = take[np.linspace(0, len(take) - 1, 256, dtype=int)]
    pairs = np.stack([i[take], j[take]], axis=1)
    points = np.concatenate([pos, pos[pairs].mean(axis=1)])
    ijk = (points @ np.linalg.inv(cell)) * np.array(shape)
    corner = np.floor(ijk).astype(np.int64)
    frac = ijk - corner
    grid = grid.reshape(shape)
    value = np.zeros(len(points))
    for delta in np.ndindex(2, 2, 2):
        weights = np.where(np.asarray(delta), frac, 1 - frac).prod(axis=1)
        address = tuple(((corner + np.asarray(delta)) % np.asarray(shape)).T)
        value += grid[address] * weights * scale
    return {
        "grid_shape": list(shape),
        "integral_e": float(integral),
        "site_density_e_a3": value[: len(pos)].tolist(),
        "pairs": pairs.tolist(),
        "distances_angstrom": distances[take].tolist(),
        "midpoint_density_e_a3": value[len(pos) :].tolist(),
    }


def crystal_probes(shard, path, stats, signals):
    cols = [
        "immutable_id",
        "cartesian_site_positions",
        "lattice_vectors",
        "charge_density_grid_shape",
        "charge_density",
    ]
    file = pq.ParquetFile(path)
    row = 0
    for batch in file.iter_batches(columns=cols, batch_size=16, use_threads=False):
        for i in range(len(batch)):
            density = batch["charge_density"][i]
            if density.is_valid and len(density):
                p = probe(
                    density.values.to_numpy(),
                    batch["charge_density_grid_shape"][i].as_py(),
                    batch["lattice_vectors"][i].as_py(),
                    batch["cartesian_site_positions"][i].as_py(),
                    chgcar=True,
                )
                signals.append(
                    dict(
                        source=shard.source.id,
                        object=shard.path,
                        source_row=row,
                        system=batch["immutable_id"][i].as_py(),
                        **p,
                    )
                )
                stats["charge_grid_points"] += len(density)
            else:
                stats["missing_charge_grid"] += 1
            row += 1
    if row != file.metadata.num_rows:
        raise ValueError("Incomplete density read")
