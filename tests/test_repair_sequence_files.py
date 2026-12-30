"""Cross-check the first load and its 29-atom excerpt before running another path."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def cases():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "path", [str(Path("scripts").resolve()), *sys.path])
        from workshop import repair_sequences as job

        if not job.a.OUT.exists():
            pytest.skip("No independent measurements")
        yield job, job.setup()


def test_first(cases):
    t, (_, items, archive, prior, plan) = cases
    assert len(items) == 4 and prior["tests"] == 96
    ref = t.g.anchor.markers(plan, archive["parent"])
    for key in items:
        for mode in t.g.seq.MODES:
            level, axis = t.g.seq.schedule(mode)[0]
            example = archive["records"][level][key]
            trial = dict(
                zero=example["zero"],
                steps=[dict(level=level, axis=axis, pulse=example["loads"][axis])],
            )
            known = archive["patches"][level][key]
            patches = {"start": known["zero"], "on-1": known[axis], "off-1": known[axis + ".off"]}
            out = t.g.shapes(trial, patches, ref)
            assert out["unloaded"] == 2 and out["loaded"] == 1
            fail = deepcopy(patches)
            fail["off-1"]["state"] = "e" * 64
            with pytest.raises(ValueError):
                t.g.shapes(trial, fail, ref)


def test_published(cases):
    t, (data, _, initial, prior, plan) = cases
    if not t.OUT.exists():
        pytest.skip("No new path records")
    raw = t.op.archive(t.RAW, None, False)
    result = t.g.report(data[0], prior, raw, data[1], data[2], initial, plan)
    assert result["requests"] == 192
    t.op.write_once(t.OUT, t.encode(dict(**t.meta(), raw=t.digest(t.RAW), **result)), True)
    raw[t.g.ROLES[0]].pop("descending")
    with pytest.raises(ValueError):
        t.g.report(data[0], prior, raw, data[1], data[2], initial, plan)
