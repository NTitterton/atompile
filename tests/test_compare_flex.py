"""Failed steps have no state. Compare the complete prefixes of two fresh runs."""

from pathlib import Path

import pytest


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import compare_flex as c

    roots = tmp_path / "one", tmp_path / "two"
    plan = {u: [1, 5] for u in ("A", "B", "C")}
    header = {"settings": "controlled"}
    for root in roots:
        root.mkdir()
        passed = {}
        for uid, count in zip(plan, (0, 5, 9), strict=True):
            folder = root / uid
            folder.mkdir()
            names = [
                "zero.bin",
                *(f"{j}.{t}.bin" for j in [1, 5] for t in [500, -500, 1000, -1000]),
            ]
            for name in names[:count]:
                (folder / name).write_bytes(b"state")
            details = (
                dict(
                    failure="Non-finite state",
                    measurement=None,
                    partial={k: c.digest(folder / k) for k in names[:count]},
                )
                if count < 9
                else dict(failure=None, measurement={})
            )
            record = root / (uid + ".json")
            record.write_bytes(c.audit.encode(details))
            passed[uid] = c.digest(record)
        (root / "PASS.json").write_bytes(c.audit.encode(passed))
        (root / "INPUTS.json").write_bytes(c.audit.encode(header))
    return c, *roots, header, plan


def test_preserve_early_stops(setup):
    c, a, b, h, p = setup
    report = c.compare(a, b, h, p)
    assert report["states"] == 14 and report["state_bytes"] == 70
    assert report["partial"]["A"]["partial"] == 0
    assert report["partial"]["B"]["partial"] == 5
    (a / "REPEATED.json").write_bytes(c.audit.encode(report["measurements"]))
    assert c.compare(a, b, h, p) == report
    assert len(c.audit.repeated(a, h, list(p))) == 3


@pytest.mark.parametrize(
    "rel", ["A.json", "B/zero.bin", "C/1.-1000.bin", "INPUTS.json", "PASS.json"]
)
def test_changed(setup, rel):
    c, a, b, h, p = setup
    (a / rel).write_bytes(b"new")
    with pytest.raises(ValueError):
        c.compare(a, b, h, p)


@pytest.mark.parametrize("rel", ["A/zero.bin", "B/5.500.bin", "C/extra", "x", "REPEATED.json"])
def test_unexpected(setup, rel):
    c, a, b, h, p = setup
    (b / rel).write_bytes(b"extra")
    with pytest.raises(ValueError):
        c.compare(a, b, h, p)


def test_no_reuse(setup):
    c, a, b, h, p = setup
    with pytest.raises(ValueError):
        c.compare(a, a, h, p)
    path = b / "C/zero.bin"
    path.unlink()
    path.hardlink_to(a / "C/zero.bin")
    with pytest.raises(ValueError):
        c.compare(a, b, h, p)
