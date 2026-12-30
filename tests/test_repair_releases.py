"""Cross-check the CPU-only release index against the numerical builders."""

from pathlib import Path

import pytest

from atompile import repair_releases as r


def test_namespace():
    assert r.inventory()["repairs"]["test"] == 49 * 480
    assert len(r.scripts(r.CODES)) == 19
    assert len(r.scripts(r.OPERATORS)) == 8
    assert r.files(Path("reports"))["results.json"] == Path("reports/one-tooth-results.json")
    for k in ("one-tooth-fit-plain.json", "one-tooth-fit-guided.json"):
        assert k in r.files(Path("reports"))


def test_paths():
    pytest.importorskip("pyarrow")
    pytest.importorskip("torch")
    from nanollm.workshop import repair_package as p

    assert r.files(Path("reports")) == p.archive.sources()
    paths = r.model_files(Path("reports"))
    assert {k: v.resolve() for k, v in paths.items()} == {
        k: v.resolve() for k, v in p.sources().items()
    }
    assert r.inventory() == p.api.COUNTS
    assert len(p.api.score.METHODS) * p.api.act.N == 11520
    assert r.MODES == p.task.MODES
    assert r.scripts(r.OPERATORS) == p.b.a.modules(
        p.w, p.sh, p.player, p.p, p.f, p.role_io, p.earlier, p.p.audit
    )
    assert callable(p.archive.a.m.f.budget)


def test_release():
    root = Path("artifacts/experiments")
    folders = [root / k for k in (r.DATA, r.PLAYERS)]
    if not all((k / "manifest.json").is_file() for k in folders):
        pytest.skip("Public data and adapter copies needed for receipt comparisons")
    reports = Path("reports")
    data = r.read(reports / "one-tooth-dataset.json")
    receipt = r.integrity.verify(folders[0], sha256=data["sha256"])
    r.dataset(folders[0], reports, data, receipt)
    assert r.adapter(folders[1], reports)["experiment"] == r.integrity.TOOTH_REPAIRERS
    with pytest.raises(ValueError):
        r.dataset(folders[0], reports, {**data, "choices": "0" * 64}, receipt)
