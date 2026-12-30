"""Reconcile the portable viewer with every published atom and setting."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest


def test_drawings(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import limits as view

    html = view.FILE.read_text()
    payload = json.loads(html.split('id="data">')[1].split("</script>")[0])
    geom = payload.pop("art")
    assert payload == view.catalog.catalog()
    assert view.page(payload, geom) == html
    assert (geom["ticks"], geom["axial"], geom["register"]) == (500, -5.75, 5)
    assert set(geom["masks"]) == {x["follower"] for x in payload["rows"]}

    def read(raw):
        return np.frombuffer(base64.b64decode(raw, validate=True), dtype="<i2").reshape(-1, 4)

    driver = read(geom["driver"])
    points = read(geom["points"])
    assert len(driver) == 4518
    count = 0
    setups = {}
    for case in payload["rows"]:
        for source, name in case["sources"].items():
            setups[source, name, case["mount"]] = case
    for key, rig in view.drawings(view.catalog.LINEUPS[-1]):
        row = setups.pop(key)
        mesh, ax = rig.assembly()
        assert view.f.signature(mesh.follower) == row["follower"]
        assert view.f.signature(mesh.driver) == view.catalog.S8
        assert [ax.span, ax.axial, ax.clock] == [row["span_A"], geom["axial"], geom["register"]]
        drawn = base64.b64decode(geom["masks"][row["follower"]], validate=True)
        mask = np.unpackbits(np.frombuffer(drawn, dtype=np.uint8), bitorder="little")
        assert len(points) <= len(mask) < len(points) + 8
        assert not mask[len(points) :].any()
        follower = points[mask[: len(points)].astype(bool)]
        assert row["atoms"] == len(driver) + len(follower)
        for rotor, shown, angle in [
            (mesh.driver, driver, 0),
            (mesh.follower, follower, np.pi + mesh.follower.period * 5.5),
        ]:
            assert np.isin(shown[:, 0], [1, 6]).all()
            atoms = rotor.placed(angle)
            q = np.column_stack((atoms.numbers, np.rint(atoms.xyz * 500))).astype("<i2")
            assert np.max(np.abs(atoms.xyz - q[:, 1:] / 500)) <= 0.00100001
            assert sorted(x.tobytes() for x in q) == sorted(x.tobytes() for x in shown)
        count += 1
    assert not setups and count in (12, 94)
    bad = driver[:1].repeat(2, axis=0)
    with pytest.raises(ValueError, match="Overlapping"):
        view.pack({"repeated": bad})
