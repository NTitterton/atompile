"""No anonymous or unidentified sources may enter the model index."""

from pathlib import Path

import pytest

from atompile import neighbor_release as q
from nanollm.workshop import neighbor_package as pkg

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
        pytest.skip("Waiting for exported neighbor weights")
    report = q.read(pkg.EXPORT)
    proof = q.read(pkg.AUDIT)
    dataset = q.read(pkg.archive.RECEIPT)
    assert report["dataset"] == dataset["sha256"] == proof["recovery"]["dataset"]
    assert proof["model"] == report["model"]
    assert all(v == report[k] for k, v in q.implementation().items())
    assert report["sources"] == q.checks.pins(q.files(REPORTS))
    assert sorted(proof["operators"]) == sorted(report["adapters"])
    assert (
        proof["recovery"]["predictions"] == 25 * 1024 and proof["recovery"]["logits"] == 1272 * 1024
    )
    if pkg.STAGE.is_dir() and (REPORTS / "neighbor-players-replay.json").is_file():
        assert q.adapter(pkg.STAGE, REPORTS) == report["model"]
