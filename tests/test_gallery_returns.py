"""Compare the offline wheel with the replayed load and release states."""

import base64
import gzip
import hashlib
import json
import math
import struct

import pytest

from scripts import gallery_returns as release


def payload():
    raw = release.FILE.read_bytes()
    assert raw.startswith(release.PREFIX) and raw.endswith(b";\n")
    assert b"<" not in raw
    return json.loads(raw[len(release.PREFIX) : -2])


def test_rebuild():
    data, proof = release.bundle()
    assert data == release.FILE.read_bytes()
    assert release.encode(proof) + b"\n" == release.REVIEW.read_bytes()
    assert hashlib.sha256(data).hexdigest() == proof["sha256"]
    assert proof["bytes"] == len(data) < 8_000_000
    assert (proof["sites"], proof["context"], proof["states"], proof["cases"]) == (86, 169, 11, 5)
    assert (proof["atoms"], proof["bonds"]) == (10095, 14931)


def test_controls_and_source():
    data = payload()
    with gzip.open(release.PATHS) as source:
        steps = json.load(source)
    with gzip.open(release.RAW) as source:
        found = json.load(source)
    assert data["source"] == release.PIN
    assert data["drawing"] == "four-04-07-14-15"
    assert data["numbers"] == found["drawing"]["numbers"]
    assert data["bonds"] == found["drawing"]["bonds"]
    assert data["states"] == found["states"]
    assert list(t["key"] for t in data["trials"]) == [
        "half.26+",
        "fifth.26+",
        "half.37+",
        "half.26-",
        "half.37-",
    ]
    for i, case in enumerate(data["trials"]):
        scale, load = case["key"].split(".")
        step = steps[data["drawing"] + "-" + scale]
        path = step["directions"][load]
        levels = [535, 1070] if scale == "half" else [215, 430, 640, 855, 1070]
        sign = 1 if i < 3 else -1
        assert case["levels"] == [sign * q for q in levels]
        assert case["returned"] is (i >= 3) and not case["passed"] and case["twist_mdeg"] > 40
        assert (-0.01838 < case["return_eV"] < -0.01836) if i < 3 else abs(case["return_eV"]) < 1e-8
        for key, raw in [
            ("zero", step["zero"]),
            (case["key"] + ".on", path["points"][-1]["entry"]),
            (case["key"], path["release"]),
        ]:
            state = base64.b64decode(data["states"][key], validate=True)
            assert len(state) == 10095 * 48
            assert (
                hashlib.sha256(state).hexdigest()
                == raw["record"]["state_sha256"]
                == data["hashes"][key]
            )


def test_patch_and_bonds():
    data = payload()

    def points(key):
        return list(
            struct.iter_unpack("<3d24x", base64.b64decode(data["states"][key], validate=True))
        )

    start = points("zero")
    for case in data["trials"][:3]:
        residual = [math.dist(x, y) for x, y in zip(start, points(case["key"]), strict=True)]
        assert [i for i, r in enumerate(residual) if r >= 0.05] == data["sites"]
        assert residual.index(max(residual)) == 6046
    for i, x in enumerate(start):
        assert (i in data["context"]) == any(math.dist(x, start[j]) <= 4 for j in data["sites"])
    nums = base64.b64decode(data["numbers"], validate=True)
    edges = list(struct.iter_unpack("<HH", base64.b64decode(data["bonds"], validate=True)))
    assert nums[6046] == 1 and nums[3498] == nums[3465] == 6
    assert (3465, 6046) in edges and (3463, 3465) in edges
    end = points("half.26+")
    dl = math.dist(end[3463], end[3465]) - math.dist(start[3463], start[3465])
    assert dl == pytest.approx(0.03274, abs=0.000005)


def test_source_rejects_changes(tmp_path):
    with pytest.raises(ValueError, match="Different source"):
        release.source(release.RAW, release.PIN)
    f = tmp_path / "a.gz"
    f.write_bytes(gzip.compress(b" " * (release.LIMIT + 1)))
    with pytest.raises(ValueError, match="Oversized"):
        release.source(f, release.digest(f))
    link = tmp_path / "s.gz"
    link.symlink_to(f)
    with pytest.raises(ValueError, match="Different source"):
        release.source(link, release.digest(f))
