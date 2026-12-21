"""Assemble a local multi-configuration Hugging Face dataset from audited artifacts."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from .audit import OBJECTS
from .catalog import Catalog
from .curriculum import examples
from .fetch import atomic_json, digest
from .tasks import EXCLUDE


def card_sections(text, counts, files, *, complete=False):
    """Each include line lists required tables, splits or files until the next one."""
    if "<!-- include:" not in text:
        return text
    have = set(counts) | set(files) | {f"{k}/{s}" for k in counts for s in counts[k]}
    show = True
    result = []
    for line in text.splitlines(keepends=True):
        if line.startswith("<!-- include:"):
            marker = re.fullmatch(r"<!-- include: (\*|[\w./-]+(?: [\w./-]+)*) -->", line.rstrip())
            if not marker:
                raise ValueError(f"Invalid card condition {line!r}")
            missing = set(marker[1].split()) - have - {"*"}
            if complete and missing:
                raise ValueError(f"Missing v1 card inputs {sorted(missing)}")
            show = not missing
        elif show:
            result.append(line)
    return "".join(result).rstrip() + "\n"


class Package:
    def __init__(self, path, *, link_large=True):
        self.path = path
        self.link_large = link_large
        self.configs = defaultdict(lambda: defaultdict(list))
        self.totals = defaultdict(lambda: defaultdict(int))
        self.files = {}
        self.schemas = {}

    def add(self, source, key, *, sha256=None):
        """Hard links are stable across the atomic replacement used by builders."""
        if key in self.files or ".." in Path(key).parts or Path(key).is_absolute():
            raise ValueError(f"Invalid release path {key}")
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Expected a regular file {source}")
        target = self.path / key
        target.parent.mkdir(parents=True, exist_ok=True)
        if not self.link_large or source.suffix != ".parquet" or source.stat().st_size < 2**20:
            shutil.copyfile(source, target)
        else:
            try:
                os.link(source, target)
            except OSError as e:
                if e.errno != errno.EXDEV:
                    raise
                shutil.copyfile(source, target)
        measured = digest(target)
        if sha256 and sha256 != measured:
            raise ValueError(f"Changed file during staging {source}")
        self.files[key] = dict(sha256=measured, bytes=target.stat().st_size)

    def table(self, config, split, path, *, key=None, rows=None, sha256=None):
        key = key or path.name
        table = pq.ParquetFile(path)
        schema = self.schemas.setdefault(config, table.schema_arrow)
        if not table.schema_arrow.equals(schema):
            raise ValueError(f"Schema mismatch in {config}")
        count = table.metadata.num_rows
        if rows is not None and count != rows:
            raise ValueError(f"Row count mismatch in {config}/{key}")
        if not count:
            return
        entry = f"data/{config}/{split}/{key}"
        self.add(path, entry, sha256=sha256)
        self.configs[config][split].append(entry)
        self.totals[config][split] += count
        self.files[entry].update(config=config, split=split, rows=count)

    def write(self, inventory, card):
        default = "tasks_aligned" if "tasks_aligned" in self.configs else "tasks"
        n = inventory["verified_sources"]
        sources = [k for k, v in inventory.get("sources", {}).items() if v.get("full_objects")]
        description = f"{n} sources" if n != 1 else "1 source"
        if 0 < n == len(sources) <= 5:
            description += " (" + ", ".join(f"`{s}`" for s in sorted(sources)) + ")"
        fields = {
            "VERIFIED": f"{inventory['totals']['verified_bytes']:,}",
            "SOURCES": description,
            "INDEXED": f"{inventory['totals']['source_bytes']:,}",
            "CHECK": inventory["verification"],
        }
        return self.finish(card, "AtomPile", default, fields)

    def finish(self, card, title, default, fields):
        """Render one local HF card with configuration counts derived from staged files."""
        ordered = [default] + sorted(k for k in self.configs if k != default)
        ordered = [k for k in ordered if k in self.configs]
        if not ordered:
            raise ValueError("Empty release")
        hdr = [
            "---",
            f"pretty_name: {title}",
            "language:",
            "- en",
            "tags:",
            "- chemistry",
            "- materials-science",
            "- molecular-dynamics",
            "- reinforcement-learning",
            "configs:",
        ]
        table = ["| Configuration | Split | Rows |", "| --- | --- | ---: |"]
        for k in ordered:
            hdr.append(f"- config_name: {k}")
            if k == ordered[0]:
                hdr.append("  default: true")
            hdr.append("  data_files:")
            for split in sorted(self.configs[k]):
                hdr.extend((f"  - split: {split}", f'    path: "data/{k}/{split}/*.parquet"'))
                table.append(f"| `{k}` | {split} | {self.totals[k][split]:,} |")
        hdr.append("---")
        body = card_sections(card.read_text(), self.totals, self.files)
        for tag, replacement in {"COUNTS": "\n".join(table), **fields}.items():
            if "{{" + tag + "}}" not in body:
                raise ValueError(f"Missing card field {tag}")
            body = body.replace("{{" + tag + "}}", replacement)
        (self.path / "README.md").write_text("\n".join(hdr) + "\n\n" + body)
        manifest = dict(
            counts=dict(self.totals),
            files=self.files,
            readme_sha256=digest(self.path / "README.md"),
        )
        atomic_json(self.path / "manifest.json", manifest)
        return manifest


def from_inventory(pkg, root, inventory, catalog):
    objects = inventory / "objects.parquet"
    coverage = json.loads((inventory / "coverage.json").read_bytes())
    if coverage["inventory_sha256"] != digest(objects):
        raise ValueError("Inventory digest mismatch")
    if not pq.ParquetFile(objects).schema_arrow.equals(OBJECTS):
        raise ValueError("Wrong inventory schema")
    pkg.table("inventory", "catalog", objects, rows=coverage["totals"]["objects"])
    pkg.add(inventory / "coverage.json", "provenance/coverage.json")
    pkg.add(catalog / "catalog.json", "provenance/catalog.json")
    pkg.add(catalog / "objects.csv", "provenance/objects.csv")
    source_lock = Catalog.load(catalog)
    lock = {s.token: s for s in source_lock.shards}
    seen = set()
    pkg.add(
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
        "provenance/Diamond_Machine_Parts.LICENSE",
    )
    rows = pq.ParquetFile(objects).read().to_pylist()
    for row in rows:
        item = lock.get(row["lock_id"])
        if (
            item is None
            or item.token in seen
            or (item.source.id, item.path, item.size, item.checksum, item.url)
            != (row["source"], row["object"], row["bytes"], row["checksum"], row["url"])
        ):
            raise ValueError("Inventory does not match the selected source lock")
        seen.add(item.token)
        if row["status"] != "processed":
            continue
        source = row["source"]
        split = "audit" if source in EXCLUDE or row["role"] == "audit" else "pool"
        for key in ("frame", "signal"):
            file = row[f"{key}_file"]
            if not file:
                continue
            path = Path(file)
            if (
                len(path.parts) != 3
                or path.parts[1] != source
                or path.name != row["lock_id"][:16] + ".parquet"
            ):
                raise ValueError("Inconsistent inventory key")
            cfg = path.parts[0]
            if cfg not in ("frames", "phonons", "density", "population", "orbitals"):
                raise ValueError("Unknown physical table")
            pkg.table(
                cfg,
                split,
                root / path,
                key=source + "-" + path.name,
                rows=row["frames"] if key == "frame" else row["signal_rows"],
                sha256=row[key + "_sha256"],
            )
    if sum(pkg.totals.get("frames", {}).values()) != coverage["totals"].get("frames", 0):
        raise ValueError("Frame accounting mismatch")
    if coverage["totals"].get("full_objects"):
        from .selection import from_inventory as selected

        with tempfile.TemporaryDirectory() as tmp:
            spec = Path(tmp) / "selection.json"
            atomic_json(spec, selected(source_lock, rows, coverage["totals"]))
            pkg.add(spec, "provenance/selection.json")
    return coverage


def add_machines(pkg, root):
    pkg.table("cad", "reference", root / "reference.parquet")
    for split in ("train", "validation", "test"):
        pkg.table("bearings", split, root / "bearings" / (split + ".parquet"))
    for key in ("fields", "loads", "moving"):
        for file in sorted((root / "gears" / key).glob("*/*.parquet")):
            pkg.table("gear_" + key, file.parent.name, file)
    for filename in ("md22", "md22-aimnet", "classic", "spin", "pinion"):
        path = root / (filename + ".parquet")
        if path.exists():
            pkg.table(filename.replace("-", "_"), "audit", path)


def add_drive_environment(pkg, file):
    """Attach the compact full league as a sidecar to the original motion tables."""
    from nanollm import drive_game
    from nanollm.gears import kinetic
    from nanollm.revision import episode

    src = file.with_name(file.name + ".receipt.json")
    info = json.loads(src.read_bytes())
    if (
        info["sampling"] != "all"
        or info["format"] != drive_game.FORMAT
        or set(info["files"]) != set(drive_game.SPLITS)
        or info["bytes"] != file.stat().st_size
        or info["simulator"]
        != {
            "arena": digest(Path(drive_game.__file__)),
            "feedback": digest(Path(episode.__file__)),
            "scores": digest(Path(kinetic.__file__)),
            "export": digest(Path("scripts/drive_export.py")),
        }
    ):
        raise ValueError("Expected a complete drive export with the active simulator")
    records = drive_game.load(file, sha256=info["sha256"])
    for role, signature in info["files"].items():
        source = f"data/design/{role}/drive.parquet"
        if (
            signature["file"] != pkg.files[source]["sha256"]
            or signature["inputs"] != pkg.files[f"provenance/briefs/drive-{role}.json"]["sha256"]
            or signature["count"] != len(records[role])
            or any(
                ex.id != r.id
                for ex, r in zip(examples([pkg.path / source]), records[role], strict=True)
            )
        ):
            raise ValueError("Different portable gear requests")
    if sum(map(len, records.values())) != info["requests"]:
        raise ValueError("Incorrect drive population")
    pkg.add(src, "environment/drive.json.gz.receipt.json")
    pkg.add(file, "environment/drive.json.gz", sha256=info["sha256"])


def add_briefs(pkg, folder):
    """Validate identities and family disjointness across all available machine tasks."""
    roles = {"train": "train", "play": "train", "validation": "validation", "test": "test"}
    ids = set()
    splits = {}
    for task in ("bearing", "gear", "drive"):
        for role, split in roles.items():
            source = folder / task / (role + ".parquet")
            if not source.exists():
                continue
            record = source.with_suffix(".json")
            info = json.loads(record.read_bytes())
            if (info["task"], info["role"], info["split"]) != (task, role, split):
                raise ValueError("Wrong machine source or split")
            counts = Counter()
            for row in examples([source]):
                if (
                    row.task != task
                    or row.split != split
                    or splits.setdefault(row.group, split) != split
                    or row.id in ids
                ):
                    raise ValueError("Overlapping or mislabeled machine prompts")
                ids.add(row.id)
                counts[row.group] += 1
            if not counts or dict(counts) != info["groups"]:
                raise ValueError("Incomplete group accounting")
            for path, checksum in info.get("input_hashes", {}).items():
                key = f"data/gear_moving/{split}/{path}"
                if pkg.files.get(key, {}).get("sha256") != checksum:
                    raise ValueError("Missing moving data for the machine briefs")
            pkg.add(record, f"provenance/briefs/{task}-{role}.json")
            pkg.table(
                "design",
                role,
                source,
                key=task + ".parquet",
                rows=info["count"],
                sha256=info["sha256"],
            )
    if not ids:
        raise ValueError("No machine briefs to package")


def add_tasks(pkg, folder, report):
    metadata = json.loads(report.read_bytes())
    pkg.add(report, "provenance/tasks.json")
    for filename, proof in sorted(metadata["files"].items()):
        split, name = Path(filename).parts
        if split not in ("train", "validation", "test") or not name.endswith(".parquet"):
            raise ValueError("Invalid supervision split")
        pkg.table("tasks", split, folder / filename, rows=proof["rows"], sha256=proof["sha256"])
    for split, count in pkg.totals["tasks"].items():
        if count != metadata["counts"][split]:
            raise ValueError("Task counts disagree")


def add_comparisons(pkg, folder):
    """The two sets of frame and orbital inputs must be present in this exact build."""
    report = folder / "manifest.json"
    records = json.loads(report.read_bytes())
    pkg.add(report, "provenance/method-pairs.json")
    accepted = 0
    for filename, info in sorted(records["files"].items()):
        split, name = Path(filename).parts
        if split not in ("train", "validation", "test") or not name.endswith(".parquet"):
            raise ValueError("Invalid comparison partition")
        for relative, expected in info["inputs"].items():
            kind, source, part = Path(relative).parts
            if kind not in ("frames", "orbitals") or source not in ("pcq-b3lyp", "pcq-pm6"):
                raise ValueError("Unexpected method-pair input")
            key = f"data/{kind}/pool/{source}-{part}"
            if pkg.files.get(key, {}).get("sha256") != expected:
                raise ValueError("Method comparison does not belong to this build")
        pkg.table(
            "method_pairs", split, folder / filename, rows=info["rows"], sha256=info["sha256"]
        )
        accepted += info["rows"]
    if accepted != records["counts"]["accepted"]:
        raise ValueError("Missing comparison pairs")


def add_spectrum_audit(pkg, report, pairs):
    """The interpretation of the source units belongs to this exact collection."""
    observed = json.loads(report.read_bytes())
    checked = {
        Path(k).name: v["sha256"]
        for k, v in pkg.files.items()
        if k.startswith("data/orbitals/pool/pcq-")
    }
    if (
        not checked
        or observed["inputs"] != checked
        or not pairs
        or observed["gap_transfer"]["source"] != digest(pairs / "manifest.json")
        or set(observed["sources"]) != {"pcq-b3lyp", "pcq-pm6"}
        or any(v["outside_grid"] for v in observed["sources"].values())
    ):
        raise ValueError("Unmatched orbital-energy audit")
    pkg.add(report, "provenance/orbital-units.json")


def add_frozen_science(pkg, folder):
    """Preserve the exact benchmark texts even when the task generator has advanced."""
    ids, groups = set(), {}
    for subset, name in (("science", "trial"), ("extra", "continuation")):
        record = folder / subset / "manifest.json"
        metadata = json.loads(record.read_bytes())
        pkg.add(record, f"provenance/{name}-science.json")
        for split in ("train", "validation", "test"):
            if split not in metadata:
                continue
            file = folder / subset / (split + ".parquet")
            for ex in examples([file]):
                if ex.id in ids or ex.split != split or groups.setdefault(ex.group, split) != split:
                    raise ValueError("Frozen science splits overlap")
                ids.add(ex.id)
            proof = metadata[split]
            pkg.table(name + "_science", split, file, rows=proof["rows"], sha256=proof["sha256"])


def add_tooth_study(pkg, folder):
    """Keep within-machine operating conditions separate from the whole-pair benchmark."""
    from .tooth import CASES, EDIT

    proof = folder / "manifest.json"
    info = json.loads(proof.read_bytes())
    if info["decision"]["signature"] != info["recipe_sha256"]:
        raise ValueError("Changed tooth selection")
    package = info["files"]
    roles = ("rotors", "training", "qualification", "selection", "evaluation", "refinement")
    if set(package) != set(roles):
        raise ValueError("Incomplete tooth study")
    for role in roles:
        path = folder / (role + ".parquet")
        table = pq.ParquetFile(path)
        is_reference = role == "rotors"
        split = "reference" if is_reference else role
        schema = EDIT if is_reference else CASES
        if not table.schema_arrow.equals(schema) or set(
            table.read(columns=["split"])["split"].to_pylist()
        ) != {split}:
            raise ValueError("Invalid tooth table or split")
        if not is_reference and set(
            table.read(columns=["recipe_sha256"])["recipe_sha256"].to_pylist()
        ) != {info["recipe_sha256"]}:
            raise ValueError("Changed tooth recipe")
        pkg.table(
            "rotor_edits" if is_reference else "tooth_study",
            split,
            path,
            rows=package[role]["rows"],
            sha256=package[role]["sha256"],
        )
    pkg.add(proof, "provenance/tooth-study.json")


def stage(
    dest,
    root,
    inventory,
    *,
    tasks=None,
    task_report=None,
    machines=False,
    briefs=None,
    cycles=None,
    retrofit=None,
    spindown=None,
    drift=None,
    drift_frames=None,
    md22_motion=None,
    revisions=None,
    integrated=None,
    cycle_filter=None,
    drive_environment=None,
    pairs=None,
    spectra=None,
    frozen=None,
    teeth=None,
    endurance=None,
    mount_game=None,
    confirmation=None,
    speed=None,
    assembly=None,
    library=None,
    edits=None,
    powered=None,
    idler=None,
    shaft=None,
    duty=None,
    torque=None,
    radial=None,
    coupled=None,
    large=None,
    long_drive=None,
    large_motor=None,
    reducer=None,
    commission=None,
    mobile=None,
    contacts=None,
    thermal=None,
    ensemble=None,
    evidence=None,
    direction=None,
    steps=None,
    geometry_index=None,
    overlap=None,
    quality=None,
    ani_reference=None,
    ani_labels=None,
    card=Path("cards/atompile.md"),
    catalog=Path("sources"),
):
    if dest.exists():
        raise FileExistsError(f"Choose a new release location: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".release-", dir=dest.parent) as tmp:
        package = Package(Path(tmp) / "atompile")
        info = from_inventory(package, root, inventory, catalog)
        if geometry_index:
            from .index import add_release as add_index

            add_index(package, geometry_index, inventory)
        if overlap:
            if not geometry_index:
                raise ValueError("Include coordinate keys with the source comparison")
            from .overlap import add_release as add_comparisons_by_geometry

            add_comparisons_by_geometry(package, overlap, geometry_index)
        if quality:
            if not overlap:
                raise ValueError("Include source comparisons with force diagnostics")
            from .quality import add_release as add_diagnostics

            add_diagnostics(package, quality, overlap)
        if ani_reference:
            if not quality:
                raise ValueError("Include force diagnostics with original ANI vectors")
            from .ani_reference import add_release as add_reference

            add_reference(package, ani_reference, quality)
        if machines:
            add_machines(package, root)
        if briefs:
            if not machines:
                raise ValueError("Include the physical machine data with design prompts")
            add_briefs(package, briefs)
        if drive_environment:
            if not briefs:
                raise ValueError("Include the original briefs with the portable environment")
            add_drive_environment(package, drive_environment)
        if cycles:
            if not briefs:
                raise ValueError("Include drive prompts with the complete-cycle study")
            from .cycles import add_release as add_cycles

            add_cycles(package, cycles)
        if retrofit:
            from .retrofit import add_release as add_retrofit

            add_retrofit(package, retrofit)
        if spindown:
            from .spindown import add_release as add_spindown

            add_spindown(package, spindown)
        if drift:
            from .spindown import add_release as add_drift

            add_drift(package, drift, followup=True)
        if drift_frames:
            if not drift:
                raise ValueError("Full bearing frames require the matching crossover")
            from .drift_frames import add_release as add_drift_frames

            add_drift_frames(package, drift_frames, drift)
        if md22_motion:
            from .md22_motion import add_release as add_md22_motion

            add_md22_motion(package, md22_motion)
        if revisions:
            from .revisions import add_release as add_revisions

            add_revisions(package, revisions)
        if integrated:
            from .integrated import add_release as add_integrated

            add_integrated(package, integrated)
        if cycle_filter:
            from .cycle_filter import add_release as add_filter

            add_filter(package, cycle_filter, revisions)
        if tasks:
            add_tasks(package, tasks, task_report)
        if pairs:
            add_comparisons(package, pairs)
        if spectra:
            add_spectrum_audit(package, spectra, pairs)
        if frozen:
            add_frozen_science(package, frozen)
        if ani_labels:
            if not ani_reference or not frozen or not tasks:
                raise ValueError(
                    "Include original ANI vectors, frozen inputs and tasks for label checks"
                )
            from .aligned import add_release as add_aligned_tasks
            from .ani_labels import add_release as add_label_audit

            add_label_audit(package, ani_labels, ani_reference)
            add_aligned_tasks(package, ani_labels)
        if evidence:
            if not frozen:
                raise ValueError("Include the frozen science questions with their evidence")
            from .evidence import add_release as add_evidence

            add_evidence(package, evidence)
        if teeth:
            if not machines:
                raise ValueError("Include the original CAD with the tooth study")
            add_tooth_study(package, teeth)
        if endurance:
            if not teeth:
                raise ValueError("Include the tooth study with follow-up checks")
            from .endurance import add_release as add_endurance

            add_endurance(package, endurance, teeth)
        if mount_game:
            if not teeth:
                raise ValueError(
                    "Include the original tooth study with the load and alignment game"
                )
            from .mounts import add_release as add_game

            add_game(package, mount_game, teeth)
        if confirmation:
            if not mount_game:
                raise ValueError("Include the earlier stress game with the confirmation study")
            from .confirmation import add_release as add_confirmation

            add_confirmation(package, confirmation, mount_game)
        if speed:
            if not confirmation:
                raise ValueError(
                    "Include the starting geometry and confirmation study with the higher-speed results"
                )
            from .speed import add_release as add_speed

            add_speed(package, speed, confirmation)
        if assembly:
            if not machines:
                raise ValueError("Include the original CAD with the joint assembly study")
            from .assemblies import add_release

            add_release(package, assembly, root / "reference.parquet")
        if library:
            if not assembly:
                raise ValueError(
                    "The program library needs the original assembly inputs and rotors"
                )
            from .library import add_release as add_library

            add_library(package, library, assembly)
        if edits:
            if not (assembly and library):
                raise ValueError("Include both control studies with the two panels of tooth edits")
            from .edits import add_release as add_edits

            add_edits(package, edits, assembly, library)
        if powered:
            if not (assembly and library):
                raise ValueError("A powered comparison needs the paired library and assembly parts")
            from .powered import add_release as add_powered

            add_powered(package, powered, assembly, library)
        if idler:
            if not assembly:
                raise ValueError("Include both rotor catalogs with the shared idler")
            from .idler import add_release as add_idler

            add_idler(package, idler)
        if shaft:
            if not assembly:
                raise ValueError("Include the rotor catalog for the shaft-swap study")
            from .shaft import add_release as add_shaft

            add_shaft(package, shaft, assembly, root / "reference.parquet")
        if duty:
            if not (assembly and speed):
                raise ValueError(
                    "Include the standalone rotors and beam designs with the load study"
                )
            from .duty import add_release as add_duty

            add_duty(package, duty)
        if torque:
            if not (assembly and speed):
                raise ValueError("Include both rotor catalogs with the motor response study")
            from .torque import add_release as add_torque

            add_torque(package, torque)
        if radial:
            if not torque:
                raise ValueError("The passive support panel needs the matching fixed-rate controls")
            from .radial import add_release as add_support

            add_support(package, radial, torque)
        if coupled:
            if not (torque and radial):
                raise ValueError("Include both controls for joint motor and support motion")
            from .coupled import add_release as add_coupled

            add_coupled(package, coupled, torque, radial)
        if large:
            if not machines:
                raise ValueError("Include the original CAD archive with the large gear cycles")
            from .large import add_release as add_large

            add_large(package, large)
        if long_drive:
            if not large:
                raise ValueError("Include the large rotor graphs with the three-turn study")
            from .long_drive import add_release as add_long_drive

            add_long_drive(package, long_drive)
        if large_motor:
            if not (large and long_drive):
                raise ValueError("Include the S16-S32 graphs and the matched speed controls")
            from .large_motor import add_release as add_large_motor

            add_large_motor(package, large_motor, large, long_drive)
        if reducer:
            if not machines:
                raise ValueError("Include the original CAD files with the four-to-one study")
            from .reducer import add_release as add_reducer

            add_reducer(package, reducer)
        if commission:
            if not large:
                raise ValueError("Include both large rotors with the adjustment study")
            from .commission import add_release as add_commission

            add_commission(package, commission, large)
        if mobile:
            if not machines:
                raise ValueError("Include the original CAD with the mobile study")
            from .mobile import add_release as add_mobile

            for folder in [mobile] if isinstance(mobile, Path) else mobile:
                add_mobile(package, folder, root / "reference.parquet")
        if contacts:
            from .contact import add_release as add_contacts

            add_contacts(package, contacts)
        if thermal:
            if not contacts:
                raise ValueError("Include the parent geometries with the Fermi results")
            from .thermal import add_release as add_thermal

            add_thermal(package, thermal, contacts)
        if ensemble:
            if not contacts:
                raise ValueError("Include the reference contact tables with the ensemble")
            from .force_eval import add_release as add_ensemble

            add_ensemble(package, contacts, ensemble)
        if steps:
            if not contacts:
                raise ValueError("Include the original geometries with the energy steps")
            from .steps import add_release as add_steps

            add_steps(package, contacts, steps)
        if direction:
            from .direction import add_release as add_direction

            add_direction(package, direction)
        if evidence and direction and ani_labels:
            from .usage import add_release as add_usage

            add_usage(package)
        result = package.write(info, card)
        package.path.rename(dest)
    return result
