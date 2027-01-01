"""The compact game must retain the exact questions asked by every player."""

import base64
import hashlib
import json

import numpy as np
import pytest

from atompile.fetch import digest
from scripts.workshop import gallery_sweep as s


def test_column_and_byte_order():
    a = np.zeros((48, 128), bool)
    a[0, 0] = True
    a[-1, -1] = True
    assert s.mask_bytes(a) == bytes([1]) + bytes(766) + bytes([128])
    with pytest.raises(ValueError):
        s.mask_bytes(a[:, :127])


def test_trace_includes_move_changes_and_high_starts():
    m = np.zeros((48, 128), bool)
    m[47, 127] = True
    track = [0, 2, 47 * 256 + 255] + [65535] * 125
    tiny = s.compress(track)
    assert tiny == bytes([128, 0, 1, 175, 127])
    assert s.decompress(tiny, s.mask_bytes(m)) == track
    assert s.decompress(b"", s.mask_bytes(m)) == [65535] * 128
    with pytest.raises(ValueError):
        s.compress([1, 65535, 5])


@pytest.mark.parametrize(
    "bad", [[0, 1], [128, 1, 1], [128, 129], [128, 0, 128, 2], [200, 2], [175]]
)
def test_invalid_observations(bad):
    with pytest.raises(ValueError):
        s.decompress(bytes(bad), bytes(768))


def test_move_positions_match_the_public_cli():
    moves = s.episode("3122111001112221")
    assert len(set(moves)) == 48
    assert moves[30] == "3122111001012221"
    assert moves[21] == "3122111101112221"


def test_offline_pack():
    if not s.OUT.exists():
        pytest.skip("Build the gallery data first")
    raw = s.DATA.read_bytes()
    receipt = json.loads(s.OUT.read_bytes())
    assert hashlib.sha256(raw).hexdigest() == receipt["sha256"]
    assert len(raw) == receipt["bytes"] <= 8_500_000
    assert receipt["sources"] == s.PINS
    assert all(digest(s.Path(k)) == v for k, v in s.PINS.items())
    assert digest(s.Path(s.__file__)) == receipt["program"]
    site = json.loads(raw.removeprefix(b"window.nanoSweeps=").removesuffix(b";\n"))
    assert site["order"] == list(s.TEAMS)
    assert len(site["drafts"]) == 2048
    assert len(site["fine"]) == 32
    assert sum(r["calls"] for r in site["tracks"].values()) == receipt["calls"] == 2734624
    assert receipt["matchups"] == 22528
    assert site["pins"] == s.PINS
    assert site["drafts"][421][0] == "3122111001112221"
    b = base64.b64decode(site["drafts"][421][3], validate=True)
    seq = s.decompress(base64.b64decode(site["tracks"]["league"]["turns"][421], validate=True), b)
    assert seq[13:16] == [2 * (27 * 128 + 116), 2 * (21 * 128 + 21), 2 * (30 * 128 + 21) + 1]
    assert seq[46] == 2 * (30 * 128 + 125) + 1
    assert seq[127] == 2 * (30 * 128 + 64) + 1
    assert receipt["last"]["league"] == 8
    assert site["gains"][-2] == [26, 45, [63]]
    assert len(site["gains"]) == 6
    assert receipt["verified"]["league"] == 488 and receipt["verified"]["ridge"] == 526
