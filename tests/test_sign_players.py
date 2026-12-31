import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")

from nanollm.workshop import sign_players as study  # noqa: E402


def test_reverse_groups_and_models(tmp_path):
    assert study.sequence(True) == tuple(reversed(study.sequence(False)))
    assert study.sequence(False) == (("test", 0), ("test", 1))
    assert study.run.ROLES == study.game.ROLES
    a, f = study.paths(tmp_path, "test", 1, False)
    b, r = study.paths(tmp_path, "test", 1, True)
    assert a == b and f != r
    with pytest.raises(ValueError):
        study.paths(tmp_path, "train", 0, False)
    with pytest.raises(ValueError):
        study.paths(tmp_path, "test", 2, False)


def test_real_number_of_logits():
    for idx, section in enumerate(study.enc.partition("test")):
        n = 4 * (section.stop - section.start)
        size = n * 16 * 4 * len(study.game.order(False))
        assert n == study.game.CONTEXTS[idx]
        assert size + 50000 < study.BLOCK_BYTES
    assert study.VOTE_BYTES > 3_000_000


def test_no_reordered_weight_leak(monkeypatch):
    class Dummy:
        def __init__(self):
            self.coeff = {str(i) + ".lora_B.weight": torch.ones(1) for i in range(4)}

        def factors(self):
            return self.coeff

    def reader(model, states, check, role):
        return torch.cat(list(model.factors().values()))

    def restore(path, pin, model):
        for v in model.factors().values():
            v.fill_(path)

    monkeypatch.setattr(study.run, "final", reader)
    monkeypatch.setattr(study.run.prior, "restore", restore)
    weights = {k: ("forecast", i, "") for i, k in enumerate(study.game.order(False)) if k != "base"}
    model = Dummy()
    first = study.readouts(model, weights, None, lambda: None, False)
    again = study.readouts(model, weights, None, lambda: None, True)
    for i, k in enumerate(first):
        assert first[k].tolist() == again[k].tolist() == [i] * 4
