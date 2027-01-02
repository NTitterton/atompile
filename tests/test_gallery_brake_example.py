"""The browser gets exactly the nominations and physical evidence from the public example."""

from __future__ import annotations

import hashlib
import json

import pytest

from scripts.workshop import gallery_brake_example as m


def test_recover_payload(tmp_path):
    dest = tmp_path / "demo.js"
    stamp = m.build(dest)
    assert m.build(dest, verify=True) == stamp == hashlib.sha256(dest.read_bytes()).hexdigest()
    data = json.loads(dest.read_bytes().removeprefix(b"window.brakeExample=").removesuffix(b";\n"))
    assert m.g.d.encode(data["answer"]) == m.g.PREDICTION.read_bytes().rstrip(b"\n")
    assert m.g.d.encode(data["report"]) == m.g.EXAMPLE.read_bytes()
    assert m.g.from_player(data["answer"]) == data["report"]["proposal"]
    assert data["report"]["launches"] == 30720
    with pytest.raises(FileExistsError):
        m.build(dest)
    dest.write_bytes(dest.read_bytes().replace(b'"opening":11', b'"opening":10'))
    with pytest.raises(ValueError, match="Different"):
        m.build(dest, verify=True)
