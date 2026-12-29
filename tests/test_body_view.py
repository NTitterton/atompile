"""Check every displayed site and its link to the edited rotor."""

import base64
import json
from pathlib import Path

import numpy as np


def test_h16_drawing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import body_view as v

    html = v.FILE.read_text()
    assert html == v.build()
    assert "Tom Moore" in html and "Permission is hereby granted" in html
    assert "{{" not in html and "<script src" not in html
    doc = json.loads(v.SOURCE.read_bytes())
    data = json.loads(
        html.split('<script id="bodies" type="application/json">')[1].split("</script>")[0]
    )
    assert data["pin"] == v.PIN
    for k, m in zip(v.LABELS, data["models"], strict=True):
        a, b = v.body_cuts.recover(doc, k)
        encoded = np.frombuffer(base64.b64decode(m["xyz"], validate=True), dtype="<i2").reshape(
            -1, 4
        )
        tags = encoded[:, 0]
        assert len(tags) == m["atoms"] == len(b.atoms)
        assert set(tags) <= {1, 2, 6, 7}
        assert (tags == 2).sum() == m["caps"]
        assert np.array_equal(np.where(tags < 6, 1, 6), b.atoms.numbers)
        assert m["mass"] == v.body_cuts.mass(a.atoms) + v.body_cuts.mass(b.atoms)
        assert np.max(np.abs(encoded[:, 1:] / 500.0 - b.atoms.xyz)) <= 0.001000001
        if m["caps"]:
            parents, sites = b.bonds[-m["caps"] :].T
            np.testing.assert_array_equal(np.unique(parents), np.flatnonzero(tags == 7))
            np.testing.assert_array_equal(sites, np.flatnonzero(tags == 2))
        else:
            assert not (tags == 7).any()
