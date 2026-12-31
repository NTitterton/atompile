"""No anonymous or unidentified sources may enter the model index."""

from pathlib import Path

import pytest

from atompile import preserve_release as q
from nanollm.workshop import preserve_package as pkg

REPORTS = Path("reports")


def test_source():
    assert {k: v.resolve() for k, v in q.files(REPORTS).items()} == {
        k: v.resolve() for k, v in pkg.sources().items()
    }
    assert q.NAME == pkg.NAME
    src = q.read(pkg.io.FIT)["run"]["source"]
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
        pytest.skip("Waiting for exported preserve weights")
    report = q.read(pkg.EXPORT)
    proof = q.read(pkg.AUDIT)
    dataset = q.read(pkg.archive.RECEIPT)
    assert report["dataset"] == dataset["sha256"] == proof["recovery"]["dataset"]
    assert proof["model"] == report["model"]
    assert all(v == report[k] for k, v in q.implementation().items())
    assert report["sources"] == q.checks.pins(q.files(REPORTS))
    assert sorted({**proof["operators"], **proof["fixed_operators"]}) == sorted(report["adapters"])
    assert proof["recovery"]["predictions"] == 106496 and proof["recovery"]["logits"] == 5849088


def test_complete_archive(release_snapshot):
    if not (REPORTS / "preserve-players-replay.json").is_file():
        pytest.skip("Waiting for the complete model replay")
    folder = release_snapshot(q.NAME)
    assert q.adapter(folder, REPORTS) == q.read(pkg.EXPORT)["model"]


def test_records():
    assert q.CASES == pkg.api.CASES
    assert q.WIDTH == pkg.c.WIDTH and q.CHUNKS == pkg.c.CHUNKS
    assert q.key("explicit", 3) == q.key("fixed", 3) == "observed-3"
    assert q.key("shifted", 0) == "shifted-0"
    assert q.checks.pins({key: path for key, path in pkg.sources().items() if key in q.RULES}) == {
        "settings.json": pkg.io.PIN,
        "fixed-settings.json": pkg.api.one.PIN,
        "explicit-settings.json": pkg.api.wording.PIN,
    }
    for i in (-1, 4, True):
        with pytest.raises(ValueError):
            q.key("observed", i)
    assert q.LOGITS == 5849088
    assert q.LIVE == 4669440
    assert set(q.ANSWER_FILES.values()) <= {name + ".json" for name in pkg.api.PLANS.values()}
