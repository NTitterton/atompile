"""The second traversal must certify the same arrays and the exact launch mask."""

import hashlib
import json

import numpy as np
import pytest

from atompile import direct_players as cpu
from atompile.fetch import digest
from examples.benchmark import events

d = cpu.d


@pytest.mark.parametrize("model", d.MODELS)
def test_repeated_blocks(model, tmp_path):
    r = pytest.importorskip("nanollm.workshop.direct_players")
    k = "torque_bid"
    block = (k, 0, 0, 4)
    cfg = d.settings()
    rows = events.packet("torque-bid")[2]
    keys = d.players(cfg, k, model)
    scores = {key: np.full(d.shape(k, 4), i, dtype=np.float32) for i, key in enumerate(keys)}
    job = dict(model=model, synthetic=True)
    platform = {"code": "synth", "platform": "cpu"}
    stored = {}
    for reverse in [False, True]:
        request = keys[::-1] if reverse else keys
        table = cpu.compress(k, rows, request, scores)
        item = r.row(job, platform, *block, table, 1.25, reverse)
        target = r.block_path(tmp_path, item["name"], reverse)
        r.league.store(target, dict(item=item, values=table))
        assert r.read_block(tmp_path, job, platform, block, reverse) == (item, table)
        with pytest.raises(ValueError):
            r.read_block(tmp_path, dict(job, model="changed"), platform, block, reverse)
        assert item["players"] == list(request)
        stored[reverse] = table
    assert stored[True] == stored[False]
    result, mask = cpu.join(cfg, k, model, rows, {item["name"]: table}, cpu.prompt(model))
    assert not mask
    for raw in result.values():
        assert [json.loads(x)["torque_pN_nm"] for x in raw.splitlines()] == [0] * 4
    target.write_bytes(b"")
    with pytest.raises((ValueError, OSError)):
        r.read_block(tmp_path, job, platform, block, True)


def test_envelope_guards(tmp_path):
    path = tmp_path / "vote.json"
    path.write_text('{"version":1}')
    h = digest(path)
    assert cpu.read(path, h, 20) == {"version": 1}
    for pin, cap in [(h, 8), (h[:-1], 24), (hashlib.sha256(b"").hexdigest(), 32)]:
        with pytest.raises(ValueError):
            cpu.read(path, pin, cap)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        cpu.read(link, h, 100)


@pytest.mark.parametrize("model", d.MODELS)
def test_roster(model):
    dep = cpu.FIT if model == "gpt-oss" else cpu.PROOF
    if not dep.exists():
        pytest.skip("Await the verified model input")
    arg = "fit" if model == "gpt-oss" else "proof"
    job = cpu.plan(model, **{arg: digest(dep)})
    assert len(job["weights"]) == (63 if model == "gpt-oss" else 0)
    with pytest.raises(ValueError):
        cpu.plan(model, **{arg: "9" * 64})


@pytest.mark.parametrize("model", d.MODELS)
def test_public_submissions(model):
    path, _ = cpu.names(model)
    if not path.is_file():
        pytest.skip("Await both checkpoint traversals")

    def get(k):
        return events.packet(d.e.definition(k).event)[2]

    record = cpu.replay(model, digest(path), get)
    assert len(record["submissions"]["answers"]) == 9
    expected = 13 if model == "gpt-oss" else 1
    assert all(len(a) == expected for a in record["submissions"]["answers"].values())
