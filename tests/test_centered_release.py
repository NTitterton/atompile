"""No anonymous or unidentified sources may enter the model index."""

from pathlib import Path

import pytest

from atompile import centered_release as q
from nanollm.workshop import centered_package as pkg

REPORTS = Path("reports")


def test_source():
    assert {k: v.resolve() for k, v in q.files(REPORTS).items()} == {
        k: v.resolve() for k, v in pkg.sources().items()
    }
    assert q.NAME == pkg.NAME
    src = pkg.r.source()
    play = pkg.p.source()
    q.checks.source_check(src, q.CORE)
    q.checks.source_check(play, q.PLAY)
    with pytest.raises(ValueError):
        q.checks.source_check(src, q.PLAY)
    with pytest.raises(ValueError):
        q.checks.source_check({**play, q.PLAY[-1]: "a" * 64}, q.PLAY)
    assert q.implementation()["package"] == q.digest(Path(pkg.__file__))


def test_release():
    if not pkg.EXPORT.exists() or not pkg.AUDIT.exists():
        pytest.skip("Waiting for exported centered weights")
    report = q.read(pkg.EXPORT)
    proof = q.read(pkg.AUDIT)
    dataset = q.read(pkg.archive.RECEIPT)
    assert report["dataset"] == dataset["sha256"] == proof["recovery"]["dataset"]
    assert proof["model"] == report["model"]
    assert all(v == report[k] for k, v in q.implementation().items())
    assert report["sources"] == q.checks.pins(q.files(REPORTS))
    assert sorted(proof["operators"]) == sorted(report["adapters"])
    assert proof["recovery"]["predictions"] == 16 * 391 and proof["recovery"]["logits"] == 864 * 391


def test_complete_archive(release_snapshot):
    if not (REPORTS / "centered-players-replay.json").is_file():
        pytest.skip("Waiting for the complete model replay")
    folder = release_snapshot(q.NAME)
    assert q.adapter(folder, REPORTS) == q.read(pkg.EXPORT)["model"]
