"""Locate pinned inputs in a wheel, a source checkout or a private simulator build."""

from pathlib import Path

_package = Path(__file__).resolve().parent
_bundled = _package / "_assets"
if _bundled.is_dir():
    _root = _bundled
elif _package.parent.name == "src":
    _root = _package.parent.parent
else:
    # The CPU demo and lookup build put their package copies next to the inputs.
    _root = _package.parent
SOURCES = _root / "sources"
SNAPSHOTS = _root / "reports" / "snapshots.json"
CARDS = _root / "cards"
DRIVE_PREVIEW = _root / "examples" / "drive" / "preview.json.gz"
GEAR_LOOKUP = _root / "weights" / "gear-lookup.json.gz"
MOTOR_LOOKUP = _root / "weights" / "gear-motor-lookup.json.gz"
MOORE_NOTICE = _root / "third_party" / "Diamond_Machine_Parts.LICENSE"
