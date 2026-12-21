"""Trace every frozen science question back to its actual atoms and method-specific labels."""

from __future__ import annotations

import json
import re
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import records, tasks
from .archives import PHONONS
from .catalog import Catalog
from .curriculum import examples
from .fetch import atomic_json, digest
from .grids import DENSITY
from .population import POPULATION, contrast

STAGES = {"science": "trial", "extra": "continuation"}
SIDES = {"density": DENSITY, "population": POPULATION, "phonons": PHONONS}
SIDE = {"phonon": "phonons", "density": "density", "population": "population"}
SCHEMA = pa.schema(
    [
        *tasks.SCHEMA,
        pa.field("stage", pa.string()),
        pa.field("ordinal", pa.int32()),
        pa.field("lock_id", pa.string()),
        pa.field("frames", pa.list_(pa.struct(list(records.SCHEMA)))),
        *(pa.field(k, pa.struct(list(schema))) for k, schema in SIDES.items()),
    ],
    metadata={b"atompile": b"science-evidence-v1"},
)
PAYLOAD = "science_examples"


class Selections:
    """Replay the sampled pairs. Derive the ranking from the original values."""

    def __init__(self, ex, signal):
        self.task = ex.task
        info = json.loads(ex.details)
        if self.task == "density":
            self.indices = []
            for pair in info["pairs"]:
                candidates = [i for i, p in enumerate(signal["pairs"]) if pair == p]
                if len(candidates) != 1:
                    raise ValueError("Ambiguous density pair")
                self.indices.append(candidates[0])
        if self.task == "population":
            self.indices = info["sites"]

    def random(self):
        # The frame IDs are already in presentation order.
        return 0.75

    def choice(self, options, n, replace):
        pool = range(options) if isinstance(options, int) else options
        if (
            n != 2
            or replace
            or len(set(self.indices)) != 2
            or not all(v in pool for v in self.indices)
        ):
            raise ValueError("Invalid selected pair")
        return self.indices


def match_sites(row, info, lines, masked):
    """Match original printed offsets to nearest images, preserving recorded tie order."""
    c = info["center"]
    basis = np.asarray(info["basis"])
    if (
        basis.shape != (3, 3)
        or not np.isin(basis, [-1, 0, 1]).all()
        or not np.array_equal(basis.T @ basis, np.eye(3))
        or np.linalg.det(basis) != 1
    ):
        raise ValueError("Invalid basis")
    z = row["atomic_numbers"]
    if not 0 <= c < len(z) or len(z) > 2048:
        raise ValueError("Wrong central site")
    result = tasks.neighbors(row, c, limit=240000)
    if result is None:
        raise ValueError("Invalid frame for site questions")
    image_ids, offsets, radii = result
    atoms = info["neighbor_indices"]
    if len(atoms) != len(lines) or len(atoms) != min(8, len(image_ids)) or len(atoms) < 2:
        raise ValueError("Wrong number of displayed neighbors")
    selected = []
    coords = offsets @ basis
    for k, (atom, line) in enumerate(zip(atoms, lines, strict=True)):
        name = "?" if atom == c and masked else records.SYMBOLS[z[atom]]
        for j in np.flatnonzero((image_ids == atom) & (np.abs(radii - radii[k]) <= 1.0001e-8)):
            if j in selected:
                continue
            # Historical prompts used both signed and canonical zero.
            rendered = name + " " + " ".join(f"{v:.3f}" for v in coords[j])
            if line.replace(" -0.000", " 0.000") == rendered.replace(" -0.000", " 0.000"):
                selected.append(j)
                break
        else:
            raise ValueError(
                f"Unmatched neighbor {k} at center {c} in {row['source']} row {row['source_row']}"
            )
    return coords[selected], radii[selected], basis


def site(ex, row):
    """Recompute geometry and signed labels using the exact frame and displayed order."""
    info = json.loads(ex.details)
    lines = ex.prompt.splitlines()[2:-2]
    xyz, distance, basis = match_sites(row, info, lines, ex.task == "species")
    c = info["center"]
    element = records.SYMBOLS[row["atomic_numbers"][c]]
    saved = dict(center=c, basis=basis.tolist(), neighbor_indices=info["neighbor_indices"])
    if ex.task == "force":
        vector = np.asarray(row["forces_ev_a"][c]) @ basis
        axis = int(np.argmax(np.abs(vector)))
        if not 0.05 < np.linalg.norm(vector) < 30 or np.partition(np.abs(vector), 1)[
            1
        ] > 0.93 * abs(vector[axis]):
            raise ValueError("Ambiguous force direction")
        saved["target_force_ev_a"] = vector.tolist()
        answer = 2 * axis + int(vector[axis] < 0)
        options = ("+x", "-x", "+y", "-y", "+z", "-z")
        question = f"Estimate the largest signed Cartesian force component on {element} at the origin ({row['method']})."
    elif ex.task == "species":
        options = [s[2:] for s in ex.prompt.splitlines()[-2].split("  ")]
        if (
            len(options) != 4
            or len(set(options)) != 4
            or not set(options).issubset(records.NUMBERS)
        ):
            raise ValueError("Invalid species menu")
        answer = options.index(element)
        question = "Identify the masked atom at the origin."
    elif ex.task == "angle":
        # Cross/dot avoids arccos precision loss at 180 degrees.
        theta = float(
            np.degrees(np.arctan2(np.linalg.norm(np.cross(xyz[0], xyz[1])), xyz[0] @ xyz[1]))
        )
        edges = np.array([75, 100, 115, 140, 165])
        if np.min(abs(edges - theta)) < 1.0 - 1e-7:
            raise ValueError("Ambiguous angle")
        answer = int(np.searchsorted(edges, theta))
        saved["angle_deg"] = theta
        options = ("<75°", "75–100°", "100–115°", "115–140°", "140–165°", ">165°")
        question = (
            f"Which interval contains the angle between the first two neighbors at {element}?"
        )
    elif ex.task == "shell":
        m = re.search(r"within ([0-9.]+) Å", ex.prompt)
        if not m or float(m[1]) not in (1.65, 1.95, 2.4, 2.85, 3.2):
            raise ValueError("Unknown shell threshold")
        cutoff = float(m[1])
        n = int(np.sum(distance < cutoff))
        if n == 0 or np.min(abs(distance - cutoff)) < 0.005:
            raise ValueError("Ambiguous shell")
        saved["within"] = n
        answer = min(n, 5)
        options = ("0", "1", "2", "3", "4", "5 or more")
        question = f"How many listed sites are within {cutoff:g} Å of {element} at the origin?"
    else:
        raise ValueError("Unknown local property")
    body = "\n".join([question, "Nearest offsets in Å, up to eight within 5 Å", *lines])
    return tasks.brief(ex.task, row, body, options, answer, **saved)


def modes(ex, row, signal):
    """Recover original species order within a shell of equal-length vectors."""
    replay = tasks.mode_prompt(row, signal)
    if replay is None or replay.prompt == ex.prompt:
        return replay
    token = " site has neighbors in Å of "
    first, _, rest = ex.prompt.partition(token)
    visible, _, _ = rest.partition(".\n")
    labels = visible.split(", ")
    image, _, radius = tasks.neighbors(row, 0, limit=240000)
    if len(labels) != min(6, len(image)):
        raise ValueError("Different first shell")
    used = set()
    for i, tag in enumerate(labels):
        for j in np.flatnonzero(np.abs(radius - radius[i]) <= 1.0001e-8):
            printed = records.SYMBOLS[row["atomic_numbers"][image[j]]] + f" {radius[j]:.3f}"
            if j not in used and tag == printed:
                used.add(j)
                break
        else:
            raise ValueError(f"Wrong phonon shell for {ex.source} {ex.source_rows}")
    title, _, tail = replay.prompt.partition(token)
    if first != title:
        raise ValueError("Changed phonon question")
    return replace(replay, prompt=title + token + visible + ".\n" + tail.partition(".\n")[2])


def reproduce(ex, frames, signal):
    if (
        len(frames) != (2 if ex.task == "energy" else 1)
        or [r["source_row"] for r in frames] != list(ex.source_rows)
        or any((r["source"], r["object"]) != (ex.source, ex.object) for r in frames)
        or ex.source in tasks.EXCLUDE
    ):
        raise ValueError("Wrong frame provenance")
    first = frames[0]
    if signal is not None and (
        (signal["source"], signal["object"]) != (ex.source, ex.object)
        or (
            signal["system"] != first["series"]
            if ex.task == "phonon"
            else signal["source_row"] != first["source_row"]
        )
    ):
        raise ValueError("Wrong measurement provenance")
    rng = Selections(ex, signal)
    if ex.task == "population":
        replay = contrast(first, signal, rng)
    elif ex.task == "phonon":
        replay = modes(ex, first, signal)
    elif ex.task == "density":
        replay = tasks.charge_prompt(first, signal, rng)
    elif ex.task == "energy":
        replay = tasks.energy_prompt(*frames, rng)
    else:
        replay = site(ex, first)
    if replay is None:
        raise ValueError(f"Ineligible {ex.task} example {ex.id}")
    if replay != ex:
        # At 0 and 180 degrees the original arccos can lose several digits.
        a, b = replay.row(), ex.row()
        left, right = json.loads(a.pop("details")), json.loads(b.pop("details"))
        delta = None
        if ex.task == "angle":
            delta = abs(left.pop("angle_deg") - right.pop("angle_deg"))
        if a != b or left != right or delta is None or not delta <= 2e-6:
            raise ValueError(
                f"Cannot reproduce {ex.task} {ex.id} from {ex.source} {ex.source_rows}"
            )
        return delta
    return 0.0


def fetch_rows(file, schema, column, wanted):
    """Read narrow key columns first. Parse only row groups that overlap the selection."""
    table = pq.ParquetFile(file)
    if not table.schema_arrow.equals(schema):
        raise ValueError(f"Wrong physical evidence schema {file.name}")
    pool = pa.array(sorted(wanted), type=schema.field(column).type)
    found = {}
    for i in range(table.num_row_groups):
        keys = table.read_row_group(i, columns=[column], use_threads=False).column(0)
        indices = pc.indices_nonzero(pc.is_in(keys, value_set=pool))
        if len(indices):
            selected = table.read_row_group(i, use_threads=False).take(indices)
            for r in selected.to_pylist():
                if r[column] in found:
                    raise ValueError("Nonunique source row")
                found[r[column]] = r
    if set(found) != wanted:
        raise ValueError(f"{file.name} missing {len(wanted - set(found))} source rows")
    return found


def inputs(frozen, splits, selection=()):
    locks = {(s.source.id, s.path): s for s in Catalog.load().shards}
    candidates = defaultdict(list)
    ids = set()
    groups = {}
    records_in = {}
    for subset, stage in STAGES.items():
        base = frozen / subset
        meta = json.loads((base / "manifest.json").read_bytes())
        for split in splits:
            if split not in meta:
                if subset == "science" and split == "test":
                    continue
                raise ValueError("Missing frozen question file")
            path = base / (split + ".parquet")
            source_sha = digest(path)
            recorded = meta[split]
            if (
                source_sha != recorded["sha256"]
                or pq.ParquetFile(path).metadata.num_rows != recorded["rows"]
            ):
                raise ValueError("Frozen science inputs changed")
            records_in[f"{stage}_science/{split}/{split}.parquet"] = source_sha
            for n, ex in enumerate(examples([path])):
                if ex.split != split or ex.id in ids or groups.setdefault(ex.group, split) != split:
                    raise ValueError("Question collision or split overlap")
                ids.add(ex.id)
                if selection and ex.source not in selection:
                    continue
                shard = locks[(ex.source, ex.object)]
                if shard.source.role != "pool":
                    raise ValueError("Unexpected evaluation-only source")
                candidates[shard.key].append((shard, stage, n, ex))
    return candidates, records_in


def part(file, rows, proofs):
    shard = rows[0][0]
    token = shard.token

    def address(kind):
        key = f"{kind}/pool/{shard.source.id}-{token[:16]}.parquet"
        path = file / kind / shard.source.id / (token[:16] + ".parquet")
        proofs[key] = digest(path)
        return path

    frame_ids = {i for *_, ex in rows for i in ex.source_rows}
    frames = fetch_rows(address("frames"), records.SCHEMA, "source_row", frame_ids)
    required = defaultdict(set)
    for *_, ex in rows:
        kind = SIDE.get(ex.task)
        if kind:
            at = ex.source_rows[0]
            required[kind].add(frames[at]["series"] if kind == "phonons" else at)
    measurements = {
        kind: fetch_rows(
            address(kind), SIDES[kind], "system" if kind == "phonons" else "source_row", keys
        )
        for kind, keys in required.items()
    }
    for _, stage, n, ex in rows:
        material = [frames[k] for k in ex.source_rows]
        kind = SIDE.get(ex.task)
        sidecar = None
        if kind:
            first = material[0]
            sidecar = measurements[kind][
                first["series"] if kind == "phonons" else first["source_row"]
            ]
        error = reproduce(ex, material, sidecar)
        yield (
            dict(
                **ex.row(),
                stage=stage,
                ordinal=n,
                lock_id=token,
                frames=material,
                **({kind: sidecar} if kind else {}),
            ),
            error,
        )


def generator_hashes():
    return {
        p.name: digest(p)
        for p in (Path(__file__), Path(tasks.__file__), Path(contrast.__code__.co_filename))
    }


def build(frozen, data, dest, *, splits=tasks.SPLITS, selection=()):
    if dest.exists():
        raise FileExistsError("Use a new evidence directory")
    if not splits or len(set(splits)) != len(splits) or set(splits) - set(tasks.SPLITS):
        raise ValueError("Invalid evidence splits")
    groups, proofs = inputs(frozen, splits, selection)
    table_counts = {s: Counter() for s in splits}
    by_task = {s: Counter() for s in splits}
    by_source = {s: Counter() for s in splits}
    by_stage = {s: Counter() for s in splits}
    buffers = {s: [] for s in splits}
    max_delta = 0.0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp = Path(td) / "records"
        tmp.mkdir()
        with ExitStack() as manager:
            writers = {
                s: manager.enter_context(
                    pq.ParquetWriter(tmp / (s + ".parquet"), SCHEMA, compression="zstd")
                )
                for s in splits
            }

            def emit(s):
                if buffers[s]:
                    writers[s].write_table(pa.Table.from_pylist(buffers[s], schema=SCHEMA))
                    buffers[s].clear()

            for j, (_, rows) in enumerate(sorted(groups.items()), 1):
                appearances = Counter()
                for row, error in part(data, rows, proofs):
                    s = row["split"]
                    table_counts[s]["rows"] += 1
                    by_task[s][row["task"]] += 1
                    by_source[s][row["source"]] += 1
                    by_stage[s][row["stage"]] += 1
                    max_delta = max(max_delta, error)
                    for frame in row["frames"]:
                        key = frame["source_row"]
                        if not appearances[key]:
                            table_counts[s]["unique_frames"] += 1
                            table_counts[s]["unique_atoms"] += frame["n_atoms"]
                        appearances[key] += 1
                        table_counts[s]["frame_references"] += 1
                    buffers[s].append(row)
                    if len(buffers[s]) >= 256:
                        emit(s)
                if j % 50 == 0 or j == len(groups):
                    print(
                        f"{j}/{len(groups)} objects, {sum(c['rows'] for c in table_counts.values())} questions",
                        flush=True,
                    )
            for s in splits:
                if not table_counts[s]["rows"]:
                    raise ValueError(f"No questions found for {s}")
                emit(s)
        files = {}
        for s in splits:
            path = tmp / (s + ".parquet")
            files[s] = dict(
                **table_counts[s],
                tasks=by_task[s],
                sources=by_source[s],
                stages=by_stage[s],
                bytes=path.stat().st_size,
                sha256=digest(path),
            )
        info = dict(
            version="science-evidence-v1",
            code=generator_hashes(),
            inputs=proofs,
            objects=len(groups),
            max_angle_delta_deg=max_delta,
            files=files,
            complete=set(splits) == set(tasks.SPLITS) and not selection,
        )
        atomic_json(tmp / "manifest.json", info)
        tmp.rename(dest)
    return info


def check_row(row):
    data = {k: row[k] for k in tasks.SCHEMA.names}
    ex = tasks.Example.read(data)
    side = SIDE.get(ex.task)
    if {k for k in SIDES if row[k] is not None} != ({side} if side else set()):
        raise ValueError("Incorrect supplemental evidence")
    return reproduce(ex, row["frames"], row.get(side))


def verify(folder):
    """Check portable Parquet records after writing, without the original data mirror."""
    snapshot = (folder / "provenance/science-evidence.json").is_file()
    filename = folder / ("provenance/science-evidence.json" if snapshot else "manifest.json")
    info = json.loads(filename.read_bytes())
    if (
        info.get("version") != "science-evidence-v1"
        or not info["files"]
        or set(info["files"]) - set(tasks.SPLITS)
    ):
        raise ValueError("Expected a science evidence directory or AtomPile snapshot")
    seen = set()
    allocations = {}
    observed = {}
    for split, meta in info["files"].items():
        path = (folder / "data" / PAYLOAD / split if snapshot else folder) / (split + ".parquet")
        if path.stat().st_size != meta["bytes"] or digest(path) != meta["sha256"]:
            raise ValueError("Recorded science evidence changed")
        table = pq.ParquetFile(path)
        if table.metadata.num_rows != meta["rows"] or not table.schema_arrow.equals(SCHEMA):
            raise ValueError("Different number or type of science examples")
        ordered = set()
        frames = {}
        count = Counter()
        stages = Counter()
        sources = Counter()
        frame_count = 0
        largest = 0.0
        for batch in table.iter_batches(128, use_threads=False):
            for row in batch.to_pylist():
                place = row["stage"], row["ordinal"]
                if (
                    place in ordered
                    or place[1] < 0
                    or row["id"] in seen
                    or row["split"] != split
                    or allocations.setdefault(row["group"], split) != split
                ):
                    raise ValueError("Duplicate example, duplicate ordinal or split conflict")
                seen.add(row["id"])
                ordered.add(place)
                for frame in row["frames"]:
                    frames[row["lock_id"], frame["source_row"]] = frame["n_atoms"]
                    frame_count += 1
                largest = max(largest, check_row(row))
                count[row["task"]] += 1
                sources[row["source"]] += 1
                stages[row["stage"]] += 1
        if (
            stages != meta["stages"]
            or count != meta["tasks"]
            or sources != meta["sources"]
            or len(frames) != meta["unique_frames"]
            or sum(frames.values()) != meta["unique_atoms"]
            or frame_count != meta["frame_references"]
            or set(stages) - set(STAGES.values())
            or (
                info["complete"]
                and ordered != {(s, i) for s, n in stages.items() for i in range(n)}
            )
        ):
            raise ValueError("Incorrect science evidence counts")
        observed[split] = dict(
            questions=sum(count.values()),
            stages=stages,
            tasks=count,
            sources=len(sources),
            unique_frames=len(frames),
            unique_atoms=sum(frames.values()),
            frame_references=frame_count,
            bytes=meta["bytes"],
            sha256=meta["sha256"],
            max_angle_delta_deg=largest,
        )
    return dict(
        version=info["version"],
        manifest_sha256=digest(filename),
        complete=info["complete"],
        contents=observed,
    )


def add_release(package, folder):
    info = json.loads((folder / "manifest.json").read_bytes())
    if (
        info.get("version") != "science-evidence-v1"
        or not info["complete"]
        or set(info["files"]) != set(tasks.SPLITS)
        or info["code"] != generator_hashes()
    ):
        raise ValueError("Evidence stage incomplete or changed")
    for key, sha in info["inputs"].items():
        f = package.files.get("data/" + key)
        if f is None or f["sha256"] != sha:
            raise ValueError(f"Evidence refers to a changed or missing source {key}")
    verify(folder)
    for split, stats in info["files"].items():
        expected = {
            stage: package.totals[stage + "_science"].get(split, 0) for stage in STAGES.values()
        }
        if Counter(stats["stages"]) != Counter(expected) or sum(expected.values()) != stats["rows"]:
            raise ValueError("Unequal stage totals")
        path = folder / (split + ".parquet")
        if not pq.ParquetFile(path).schema_arrow.equals(SCHEMA):
            raise ValueError("Evidence schema changed")
        package.table(PAYLOAD, split, path, rows=stats["rows"], sha256=stats["sha256"])
    package.add(folder / "manifest.json", "provenance/science-evidence.json")
