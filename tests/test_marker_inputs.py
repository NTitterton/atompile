"""The presentation test keeps prompts, positions and batches fixed."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import marker_order as tool  # noqa: E402


def test_ledger_rejects_missing_and_duplicates():
    with pytest.raises(ValueError):
        tool.registry({})
    plan = {"tokens": {"rows": 240, "queries": 16, "tokens": 240 * 376, "inputs": "a"}}
    with pytest.raises(ValueError):
        tool.registry({j: (None, plan) for j in range(8)})


def test_ledger_replay():
    m = tool.study
    if not m.TOKENS.exists():
        pytest.skip("Token receipt pending")
    ledger = m.d.read(m.TOKENS, m.digest(m.TOKENS))
    assert ledger["protocol"] == m.PIN and ledger["source"] == m.digest(m.Path(tool.__file__))
    assert ledger["queries"] == 30720 and ledger["tokens"] == 721920
    assert len(set(g["tokens"]["positions"] for g in ledger["groups"])) == 1
    assert [g["treatment"] for g in ledger["groups"]] == [k for k in m.ORDERS for _ in range(2)]
    assert len(set(g["drafts"] for g in ledger["groups"])) == 2
    assert ledger == tool.registry({j: (None, k) for j, k in enumerate(ledger["groups"])})
