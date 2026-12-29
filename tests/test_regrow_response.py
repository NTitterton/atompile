"""Use the same signed sequence and the exact same input after each release."""

from pathlib import Path

import pytest


@pytest.fixture
def instrument(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import regrow_response as a

    k = a.r.m.STARTS[0]
    rotor = a.part(a.r.read(a.r.ROOT)["starts"][k])
    cfg = a.r.read(a.rig.CONFIG)
    return a, cfg, rotor


def test_sequence(instrument, tmp_path, monkeypatch):
    a, cfg, part = instrument

    def probe(sim, path, frame, fields, order, name, cfg, index, prior, base, folder, verify):
        assert not verify and folder == tmp_path
        if index == 0:
            assert base is None and not prior.any()
        else:
            assert base == "zero" and prior == index - 1
        return index, "zero", dict(index=index, load=cfg["load_pN_nm"][index])

    monkeypatch.setattr(a.rig, "measure", probe)
    result = a.cycle(None, None, cfg, "updated-240317", part, tmp_path, False)
    assert result["failure"] is None
    assert [x["load"] for x in result["readings"]] == [0, 1000, 0, -1000, 0, 1000, 0, -1000, 0]


def test_keep_failure(instrument, tmp_path, monkeypatch):
    a, cfg, part = instrument
    for reason in (a.FAILURES[0], "other"):

        def stop(*args, reason=reason):
            if args[7] == 3:
                raise ValueError(reason)
            return 1, "zero", dict(index=args[7], load_pN_nm=cfg["load_pN_nm"][args[7]])

        monkeypatch.setattr(a.rig, "measure", stop)
        if reason == "other":
            with pytest.raises(ValueError, match="other"):
                a.cycle(None, None, cfg, "updated-240317", part, tmp_path, True)
        else:
            x = a.cycle(None, None, cfg, "updated-240317", part, tmp_path, True)
            assert len(x["readings"]) == 3 and x["failure"] == reason
            assert a.results.assess(cfg, x)["status"] == "unresolved"
