"""Build the complete first private AtomPile release from the audited outputs."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from . import release, workspace
from .fetch import digest

ROOT = Path("artifacts/atompile")
INVENTORY = Path("artifacts/inventory")
DEFAULT = Path("artifacts/snapshots/v1/atompile")
MOBILE = ("manual", "search", "opened", "fast", "collision", "policy-model", "policy-uniform")
CONTROLS = ("md22", "md22-aimnet", "classic", "spin", "pinion")


def inputs():
    """Explicit paths prevent mixing pilot and final datasets in a new build."""
    return dict(
        root=ROOT,
        inventory=INVENTORY,
        geometry_index=ROOT / "geometry-index",
        overlap=ROOT / "overlap",
        quality=ROOT / "quality",
        ani_reference=ROOT / "ani-reference",
        ani_labels=ROOT / "ani-labels",
        tasks=ROOT / "tasks",
        task_report=Path("reports/curriculum.json"),
        machines=True,
        briefs=Path(".local/trial"),
        cycles=ROOT / "cycles",
        retrofit=ROOT / "retrofit",
        spindown=ROOT / "spindown",
        drift=ROOT / "drift",
        drift_frames=ROOT / "drift-frames",
        md22_motion=ROOT / "md22-motion",
        revisions=ROOT / "revisions",
        integrated=ROOT / "integrated",
        cycle_filter=ROOT / "cycle-filter",
        drive_environment=ROOT / "league/drive.json.gz",
        frozen=Path(".local/trial"),
        evidence=ROOT / "evidence",
        pairs=ROOT / "pairs-final",
        spectra=Path("reports/spectra-final.json"),
        teeth=ROOT / "teeth",
        mount_game=ROOT / "mount-game",
        confirmation=ROOT / "confirmation",
        endurance=ROOT / "endurance",
        speed=ROOT / "speed",
        assembly=ROOT / "assemblies",
        library=ROOT / "library",
        edits=ROOT / "edits",
        powered=ROOT / "powered",
        idler=ROOT / "idler",
        shaft=ROOT / "shaft",
        duty=ROOT / "duty",
        torque=ROOT / "torque",
        radial=ROOT / "radial",
        coupled=ROOT / "coupled",
        large=ROOT / "large",
        long_drive=ROOT / "long-drive",
        large_motor=ROOT / "large-motor",
        reducer=ROOT / "reducer",
        commission=ROOT / "commission",
        mobile=[
            ROOT / {"manual": "mobile", "opened": "mobile-open"}.get(s, f"mobile-{s}")
            for s in MOBILE
        ],
        contacts=ROOT / "contacts",
        thermal=ROOT / "thermal",
        ensemble=Path("runs/electrons/aimnet.json"),
        direction=ROOT / "direction",
        steps=Path("runs/steps"),
    )


def required():
    """Check filenames alone before starting a long read of the physical tables."""
    paths = {
        INVENTORY / "coverage.json",
        INVENTORY / "objects.parquet",
        ROOT / "direction/test.json",
        ROOT / "direction/fit.json",
        Path("sources/v1.json"),
        Path("reports/atompile.json"),
        Path("cards/atompile.md"),
    }
    for item in inputs().values():
        if isinstance(item, Path):
            paths.add(item)
        elif isinstance(item, list):
            paths.update(p / "manifest.json" for p in item)
    paths.update(ROOT / (name + ".parquet") for name in CONTROLS)
    paths.update(
        Path(name)
        for name in workspace.mapping(workspace.TASKS, workspace.SPLITS, fields=True).values()
    )
    return sorted(paths)


def require_full(path, manifest, selection, coverage):
    """Partial experiments have their own packaging command and cannot stand in for v1."""
    files = manifest["files"]
    expected = set(workspace.mapping(workspace.AVAILABLE, workspace.SPLITS, fields=True))
    expected.update(f"provenance/mobile-{s}.json" for s in MOBILE)
    expected.update(f"data/{s.replace('-', '_')}/audit/{s}.parquet" for s in CONTROLS)
    missing = expected.difference(files)
    if missing:
        raise ValueError(f"Missing v1 simulator files: {sorted(missing)}")
    actual = json.loads((path / "provenance/selection.json").read_bytes())
    info = json.loads((path / "provenance/coverage.json").read_bytes())
    if actual != selection or info["verification"] != "raw and normalized rehashed":
        raise ValueError("The v1 source selection or verification level changed")
    for key in ("totals", "verified_sources", "complete_sources", "sources", "build"):
        if info[key] != coverage[key]:
            raise ValueError(f"The v1 audit differs in {key}")
    if not all(manifest["counts"]["tasks_aligned"][split] > 0 for split in workspace.SPLITS):
        raise ValueError("Incomplete aligned task collection")
    if sum(manifest["counts"]["frames"].values()) != coverage["totals"]["frames"]:
        raise ValueError("Different number of normalized geometries")


def build(dest=DEFAULT):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    missing = [str(x) for x in required() if not x.exists()]
    if missing:
        raise FileNotFoundError(f"Missing v1 inputs: {', '.join(missing)}")
    selection = json.loads(Path("sources/v1.json").read_bytes())
    coverage = json.loads(Path("reports/atompile.json").read_bytes())
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v1-", dir=dest.parent) as scratch:
        staged = Path(scratch) / "dataset"
        manifest = release.stage(staged, **inputs())
        require_full(staged, manifest, selection, coverage)
        release.card_sections(
            Path("cards/atompile.md").read_text(),
            manifest["counts"],
            manifest["files"],
            complete=True,
        )
        report = dict(
            sha256=digest(staged / "manifest.json"),
            files=len(manifest["files"]),
            tables=len(manifest["counts"]),
            splits=sum(map(len, manifest["counts"].values())),
            bytes=sum(x["bytes"] for x in manifest["files"].values())
            + sum((staged / x).stat().st_size for x in ("README.md", "manifest.json")),
            counts=manifest["counts"],
        )
        staged.rename(dest)
    return report
