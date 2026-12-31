"""The offline explorer must reproduce all original scores without a network."""

import base64
import io
import json
import re

import pytest

from examples.benchmark import six_orders as client
from scripts.workshop import order_atlas as atlas

m = atlas.m


def test_complete_release():
    page, info = atlas.build()
    assert atlas.PAGE.read_bytes() == page
    assert atlas.REPORT.read_bytes() == m.first.encode(info) + b"\n"
    assert info["players"] == 28 and info["questions"] == 384 and info["logits"] == 387072
    assert info["bytes"] < 3_000_000
    assert b"default-src 'none'" in page and atlas.MARK not in page
    assert not re.search(rb"fetch\s*\(|XMLHttpRequest|WebSocket|innerHTML|<script[^>]+src=", page)
    assert len(page.split(b"</script>")) == 3


def test_exact_downloads():
    page = atlas.PAGE.read_bytes()
    payload = page.split(b'<script type="application/json" id="records">', 1)[1].split(
        b"</script>", 1
    )[0]
    d = json.loads(payload)
    rows, data = m.load(atlas.PIN)
    assert [entry["id"] for entry in d["models"]] == list(m.first.POLICIES)
    assert [entry["id"] for entry in d["items"]] == [q["id"] for q in rows[: m.N]]
    assert d["grades"] == atlas.RESULT and d["record"] == atlas.PIN
    records = m.s.parse(m.REPORT.read_bytes())
    for entry in d["models"]:
        player = entry["id"]
        raw = base64.b64decode(entry["raw"], validate=True)
        scores = [list(v) for v in atlas.PACK.iter_unpack(raw)]
        assert scores == data["scores"][player]
        buf = io.BytesIO(
            b"".join(
                m.first.encode(dict(id=client.name(q), logits=v)) + b"\n"
                for q, v in zip(rows, scores, strict=True)
            )
        )
        answers = client.submission(rows, client.combine(rows, buf))
        assert m.first.sha(answers) == records["submissions"][player] == entry["submission"]


def test_strict_float_rows():
    for bad in ([], [[0.0] * 6], [[0.0] * 5], [[float("inf")] * 6], [[0.1] * 6]):
        with pytest.raises(ValueError):
            atlas.pack(bad)


def test_untrusted_text_stays_inside_data_block():
    text = "</script><p>test & score 2 < 3</p>"
    data = {"head": text}
    safe = atlas.render(data, atlas.MARK)
    assert json.loads(safe) == data and b"<" not in safe
    with pytest.raises(ValueError):
        atlas.render(data, atlas.MARK * 2)
    with pytest.raises(ValueError):
        atlas.render(data, b"no placeholder")


def test_all_six_presentations_required():
    rows = m.questions()
    items = m.s.load(m.before.KEY, m.config()["sources"][str(m.before.KEY)])
    with pytest.raises(ValueError):
        atlas.panel(items, rows[:-1])
    rows[m.N] = rows[0]
    with pytest.raises(ValueError):
        atlas.panel(items, rows)
