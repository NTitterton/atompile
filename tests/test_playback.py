import base64
import json
import re
from pathlib import Path

import numpy as np


def test_self_contained_gear_player():
    page = Path("examples/beam/gears.html").read_text()
    assert "Copyright (c) 2025 Tom Moore" in page
    data = json.loads(
        re.search(r'<script id="data" type="application/json">(.+)</script>', page)[1]
    )

    def read(key, columns):
        array = np.frombuffer(base64.b64decode(key, validate=True), dtype="<f4").reshape(
            -1, columns
        )
        assert np.isfinite(array).all()
        return array

    n = 0
    for key in ("first", "last"):
        record = data[key]
        xyz = read(record["data"], 5)
        assert len(xyz) == record["count"] and np.isin(xyz[:, 3], [1, 6]).all()
        n += len(xyz)
    assert n == data["count"] == 15824
    for mount in data["runs"].values():
        assert len(mount["cases"]) == mount["summary"]["cases"] == 16
        for result in mount["cases"].values():
            if not result.get("trace"):
                assert result["status"] == "unseated"
                continue
            table = read(result["trace"], 7)
            assert table[0, 0] == 0 and (np.diff(table[:, 0]) > 0).all()
            assert np.isclose(table[-1, 0], result["duration"])
            assert np.isclose(table[-1, 6], result["work"])
            assert (np.diff(table[:, 6]) >= 0).all()
            assert np.isclose(table[:, 4].max(), result["peak"])
            assert np.isclose(table[:, 5].min(), result["gap"])
            assert np.isclose(np.abs(table[:, 3]).max(), result["phase"])
    assert data["runs"]["original"]["cases"]["nominal"]["status"] == "collision"
