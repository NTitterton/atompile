"""Exercise provenance links before either release is indexed or uploaded."""

from pathlib import Path

import pytest

from atompile import pattern_releases as proof
from nanollm.workshop import combination_package as pair
from nanollm.workshop import pattern_package as plain

REPORTS = Path("reports")


def resolved(paths):
    return {k: p.resolve() for k, p in paths.items()}


@pytest.mark.parametrize("pkg,combined", [(plain, False), (pair, True)])
def test_exact_inputs(pkg, combined, monkeypatch):
    files = proof.dataset_files(REPORTS, combined)
    assert resolved(files) == resolved(pkg.archive.sources())
    assert resolved(proof.model_files(REPORTS, combined)) == resolved(pkg.sources())
    assert len(files) == len(set(files.values()))
    for path in (
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
    ):
        assert path.is_file() and files[path.name] == path
    assert proof.inventory(combined) == pkg.api.COUNTS
    monkeypatch.setattr(pkg.archive, "digest", lambda path: str(path))
    refs = pkg.archive.details()["scripts"]
    assert refs == proof.scripts(proof.BASE + " " + (proof.COMBINED if combined else proof.WHOLE))


def test_implementation():
    data = proof.read(plain.r.FIT)
    required = ["nanollm.workshop.pattern_fit", "atompile.whole_pattern"]
    src = data["run"]["source"]
    proof.source_check(src, required)
    changed = dict(src)
    changed["atompile.whole_pattern"] = "other"
    for bad in (
        changed,
        {**src, "../missing": "x"},
        {k: v for k, v in src.items() if k != required[0]},
    ):
        with pytest.raises(ValueError):
            proof.source_check(bad, required)
    record = proof.read(plain.p.PICKS)
    proof.source_check(record["source"], required + ["nanollm.workshop.pattern_players"])
    assert proof.stamp(record["picks"]) == plain.a.stamp(record["picks"])
    assert proof.stamp(dict(name="Δ", data=[None, 1.31])) == plain.a.stamp(
        dict(name="Δ", data=[None, 1.31])
    )


@pytest.mark.parametrize("pkg,combined", [(plain, False), (pair, True)])
def test_receipts(pkg, combined):
    if not pkg.EXPORT.is_file() or not pkg.AUDIT.is_file():
        pytest.skip("Export and audit are pending")
    study = pkg.archive
    data = proof.read(study.RECEIPT)
    release = proof.read(pkg.EXPORT)
    assert proof.pins(proof.model_files(REPORTS, combined)) == release["sources"]
    assert proof.pins(proof.dataset_files(REPORTS, combined)) == data["sources"]
    assert data["sha256"] == release["dataset"]
    if study.FOLDER.is_dir():
        verified = proof.integrity.verify(study.FOLDER, sha256=data["sha256"])
        proof.dataset(study.FOLDER, REPORTS, data, verified, combined=combined)
    if pkg.STAGE.is_dir() and (REPORTS / (pkg.NAME + "-replay.json")).exists():
        assert proof.adapter(pkg.STAGE, REPORTS, combined=combined) == release["model"]
