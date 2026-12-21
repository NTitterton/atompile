"""Exercise the public screen tables, their split keys and independent integrity checks."""

import importlib
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def screens():
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path("scripts").resolve()))
        yield importlib.import_module("package_screens")


def test_mesh_and_cad_lineage(screens):
    s = screens
    observed = s.read(s.static.REPORT)
    simulated = s.read(s.fast.RECEIPT)
    meshes = s.directory(observed, simulated).to_pylist()
    assert Counter(m["partition"] for m in meshes) == {"train": 5, "validation": 2, "test": 3}
    assert {m["mesh"] for m in meshes} == set(s.cf.PAIRS)
    assert {m["repeat_pitches"] for m in meshes} == {6, 8, 16, 32}
    with pytest.raises(ValueError, match="CAD"):
        s.directory(observed, dict(simulated, cad={}))
    simulated["params"]["S8-S16"]["pitches"] = 8
    with pytest.raises(ValueError, match="geometry"):
        s.directory(observed, simulated)


def test_estimates_on_every_register(screens):
    s = screens
    sim = s.read(s.fast.RECEIPT)
    data = s.fast.read().data
    counts = s.check_scans(data, sim["scans"])
    assert all(counts.values()) and sum(counts.values()) == 151800
    assert counts == s.read(s.REPORT)["states"]
    initial = sim["scans"]["B8-B8-k0"]
    initial["states"]["slipped"] += 1
    with pytest.raises(ValueError, match="motion"):
        s.check_scans(data, sim["scans"])


def test_release_addresses(screens):
    s = screens
    contacts = s.cf.addresses()
    positions = set(contacts)
    counts = Counter(key[:4] for key in s.fe.addresses())
    assert set(counts) < positions
    assert len(positions) == 9750 and len(counts) == 7590
    assert all(n == 20 for n in counts.values())
    pin = s.read(s.REPORT)
    assert pin["builder"] == s.digest(Path(s.__file__))
    assert pin["tables"] == {k: s.digest(p) for k, (p, _, _) in s.INPUTS.items()}


def test_screens_if_present(screens, tmp_path):
    s = screens
    root = Path("artifacts/tables/atompile")
    if not (root / "manifest.json").is_file():
        root = Path("artifacts/snapshots/v1/atompile")
    if not (root / "manifest.json").is_file() or not s.DEFAULT.exists():
        pytest.skip("Requires v1 provenance and the optional screens archive")
    snapshot = s.Snapshot(root, sha256=s.fast.settings()["parent"])
    receipt = s.read(s.REPORT)
    assert s.inspect(s.DEFAULT, receipt["sha256"], snapshot) == receipt
    copy = tmp_path / "copy"
    assert s.publish(copy, snapshot) == receipt
    with pytest.raises(FileExistsError):
        s.publish(copy, snapshot)
    (copy / "provenance/fields.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed"):
        s.inspect(copy, receipt["sha256"], snapshot)
