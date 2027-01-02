"""Check assignment of each synchronized pair of designers."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import reward_choices as g  # noqa: E402


def test_weights_designers_only():
    def group(tag, names):
        return {
            "run": {
                "seeds": {
                    str(i): {v: {"adapters": {"designer": f"{tag}-{v}-{i}"}} for v in names}
                    for i in g.p.SEEDS
                }
            }
        }

    old = group("old", g.p.STAGES)
    frozen = group("new", g.r.LAYERS)
    identities = g.study.members(old, frozen)
    assert set(identities) == set(g.study.PLAYERS) - {"base"}
    assert len(identities) == len(set(identities.values())) == 18
    assert sum(v.startswith("new-") for v in identities.values()) == 12
    assert len(g.p.sections("test")) == 2


def test_prompt_receipt():
    study = g.study
    if not study.TOKEN.exists():
        pytest.skip("Question registration pending")
    ledger = g.d.read(study.TOKEN, g.digest(study.TOKEN))
    assert ledger["tokens"] == 480 * 376 and ledger["queries"] == 7680
    assert ledger["encoder"] == g.digest(g.Path(g.__file__))
    assert all(x["tokens"]["rows"] == 240 for x in ledger["groups"])
