"""Stream indexed training frames, joining the verified ANI force archive in batches."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import force_policy, index, lookup
from .fetch import digest
from .records import SCHEMA as FRAME
from .records import exact_shape, lens

EXTRA = (
    "lock_id",
    "frame_row",
    "geometry_sha256",
    "group",
    "composition_split",
    "in_audit",
    "first",
    "first_within_source",
    "copies",
)
SCHEMA = pa.schema(
    [
        *FRAME,
        *(index.SCHEMA.field(k) for k in EXTRA),
        pa.field("force_origin", pa.string()),
        pa.field("force_discrepancy", pa.bool_()),
    ],
    metadata={b"atompile": b"stream-v1"},
)


class Cursor:
    """Take ascending ordinals from a Parquet stream with one resident batch."""

    def __init__(self, reader, batch_size):
        self.parts = reader.iter_batches(batch_size=batch_size, use_threads=False)
        self.start = 0
        self.end = 0
        self.current = None
        self.last = -1

    def take(self, ids):
        if ids[0] <= self.last or np.any(ids[1:] <= ids[:-1]):
            raise ValueError("Repeated or out-of-order ordinal")
        self.last = ids[-1]
        selected = []
        while len(ids):
            while ids[0] >= self.end:
                self.current = next(self.parts, None)
                if self.current is None:
                    raise ValueError("Row outside physical shard")
                self.start, self.end = self.end, self.end + len(self.current)
            count = int(np.searchsorted(ids, self.end))
            selected.append(self.current.take(pa.array(ids[:count] - self.start)))
            ids = ids[count:]
        if len(selected) == 1:
            return selected[0]
        return pa.Table.from_batches(selected).combine_chunks().to_batches()[0]


def aligned(data, ref, loc):
    """Match both source sequences before replacing any column of a batch."""
    if any(not ref[k].equals(loc[k]) for k in ("lock_id", "frame_row", "source_row", "n_atoms")):
        raise ValueError("ANI reference locator mismatch")
    n = loc["n_atoms"].to_numpy().astype(np.int64)
    vectors = ref["forces_ev_a"]
    order = ref["native_indices"]
    if (
        not exact_shape(vectors, n)
        or np.any(n < 1)
        or not np.array_equal(lens(order), n)
        or pc.list_flatten(order).null_count
        or ref["different"].null_count
    ):
        raise ValueError("Bad ANI label dimensions")
    starts = np.cumsum(n) - n
    indices = pc.list_flatten(order).to_numpy()
    if (
        np.any(indices < 0)
        or np.any(indices >= np.repeat(n, n))
        or not np.array_equal(np.sort(indices + np.repeat(starts, n)), np.arange(n.sum()))
    ):
        raise ValueError("Non-permutation of ANI sites")
    forces = pc.list_flatten(pc.list_flatten(vectors)).to_numpy().reshape(-1, 3)
    if not np.isfinite(forces).all():
        raise ValueError("Nonfinite ANI force")
    maxima = pa.array(np.maximum.reduceat(np.linalg.norm(forces, axis=1), starts))
    data = data.set_column(
        FRAME.get_field_index("forces_ev_a"), FRAME.field("forces_ev_a"), vectors
    )
    data = data.set_column(
        FRAME.get_field_index("max_force_ev_a"), FRAME.field("max_force_ev_a"), maxima
    )
    return data


def join(data, loc, ref):
    if any(not data[k].equals(loc[k]) for k in ("source", "object", "source_row", "n_atoms")):
        raise ValueError("Index and frame identities differ")
    present = pa.array(lens(data["forces_ev_a"]) > 0)
    if not present.equals(loc["has_forces"]):
        raise ValueError("Force availability differs")
    if ref is None:
        if not force_policy.trusted(loc["source"][0].as_py()):
            raise ValueError("This source requires independently aligned forces")
        origin = pc.if_else(present, "frame", pa.scalar(None, type=pa.string()))
        flag = pa.nulls(len(data), pa.bool_())
    else:
        data = aligned(data, ref, loc)
        origin = pa.repeat("ani_reference", len(data))
        flag = ref["different"]
    return pa.record_batch([*data.columns, *(loc[k] for k in EXTRA), origin, flag], schema=SCHEMA)


def frame_batches(
    snapshot,
    *,
    split="train",
    source=None,
    composition=None,
    required=(),
    distinct=None,
    carbon_only=False,
    batch_size=1024,
    worker=0,
    workers=1,
    sha256=None,
):
    """Yield Arrow batches in source order. The batch size is an upper bound.

    By default keep separate measurements. Use distinct="source" or "global" to keep
    the index's first within-source or first global occurrences, respectively. These
    flags are fixed before filtering on labels. Worker partitions share no objects.
    carbon_only requires carbon, permits hydrogen and excludes every other element.
    """
    if (
        split not in ("train", "validation", "test", "audit")
        or set(required) - set(lookup.LABELS)
        or distinct not in (None, "source", "global")
        or type(carbon_only) is not bool
        or any(type(v) is not int for v in (batch_size, worker, workers))
        or not 1 <= batch_size <= 32768
        or not 0 <= worker < workers
    ):
        raise ValueError("Invalid split, filter, batch size or worker")
    root = Path(snapshot)
    manifest = root / "manifest.json"
    if sha256 is not None and digest(manifest) != sha256:
        raise ValueError("Unexpected snapshot manifest")
    files = index.load(manifest)["files"]
    role = "audit" if split == "audit" else "pool"
    matches = lookup.matches(
        root, files, split, source, composition, None, required, allow_suspect=True
    )
    opened = set()
    token = None
    with ExitStack() as stack:
        for block in matches:
            if carbon_only:
                block = block.filter(
                    pc.match_substring_regex(block["group"], r"^composition/(H[0-9]+,)?C[0-9]+$")
                )
                if not len(block):
                    continue
            if distinct:
                block = block.filter(
                    block["first" if distinct == "global" else "first_within_source"]
                )
                if not len(block):
                    continue
            runs = pc.run_end_encode(block["lock_id"], run_end_type=pa.int32())
            first = 0
            for end, key in zip(runs.run_ends.to_pylist(), runs.values.to_pylist(), strict=True):
                rows = block.slice(first, end - first)
                first = end
                if int(key[:16], 16) % workers != worker:
                    continue
                if token != key:
                    if key in opened:
                        raise ValueError("Repeated source object in geometry index")
                    opened.add(key)
                    token = key
                    stack.close()
                    item = rows.slice(0, 1).to_pylist()[0]
                    path = lookup.frame_key(item, role)
                    raw = stack.enter_context(lookup.read(root, files, path, "frames", role))
                    frames = Cursor(raw, batch_size)
                    references = None
                    if item["source"] == "ani2x":
                        from .ani_reference import CONFIG
                        from .ani_reference import SCHEMA as REF

                        name = path.replace("data/frames/", "data/ani_reference/")
                        if name not in files:
                            raise ValueError("ANI-2x requires the aligned ani_reference table")
                        reader = stack.enter_context(
                            lookup.read(root, files, name, CONFIG, role, schema=REF)
                        )
                        if reader.metadata.num_rows != raw.metadata.num_rows:
                            raise ValueError("Wrong ANI reference length")
                        references = Cursor(reader, batch_size)
                for start in range(0, len(rows), batch_size):
                    loc = rows.slice(start, batch_size)
                    ids = loc["frame_row"].to_numpy()
                    data = frames.take(ids)
                    ref = references.take(ids) if references is not None else None
                    yield join(data, loc, ref)
