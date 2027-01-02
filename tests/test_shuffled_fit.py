"""Check shuffled and physical payoffs on the same examples with all three losses."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import shuffled_fit as f  # noqa: E402


def test_independent_inverse_for_both_roles():
    maps = f.o.indices("train", "shuffled")
    data = np.arange(1920 * 64, dtype=np.float32).reshape(1920, -1)
    restored = f.physical(data, maps)
    for i in (0, 123, 1800, 1919):
        for k in range(2):
            for old, new in enumerate(maps[i, k]):
                assert (
                    restored[i, 32 * k + 2 * new : 32 * k + 2 * new + 2].tolist()
                    == data[i, 32 * k + 2 * old : 32 * k + 2 * old + 2].tolist()
                )
    for x, idx in (
        (data[:30], maps),
        (data.astype(float), maps),
        (data, maps + 1),
        (data, np.zeros_like(maps)),
    ):
        with pytest.raises(ValueError):
            f.physical(x, idx)


@pytest.mark.parametrize("phase", f.p.STAGES)
def test_one_batch_in_physical_order(phase):
    rng = np.random.default_rng(7)

    def sample():
        return rng.standard_normal((1920, 64), dtype=np.float32) * 0.15

    bank = rng.integers(1_000_000, 7_500_000, size=(1920, 16, 16), dtype=np.int64)
    mixed = f.o.table(bank)
    cfg = f.p.hyperparameters(f.p.settings())
    rows = rng.permutation(1920)[:16]
    z = torch.tensor(sample()[rows], requires_grad=True)
    base = sample()
    base[:, 32:] = base[:, :32]
    neutral = torch.from_numpy(base[rows])
    anchors = None if phase == "supervised" else (sample(), base)
    ref = None if anchors is None else tuple(torch.from_numpy(x[rows]) for x in anchors)
    loss = f.game.objectives(
        z, neutral, f.game.tensors(mixed[rows], "cpu"), cfg, phase, anchors=ref
    )
    loss[:, :2].mean(0).sum().backward()
    stages = rows, z.grad.numpy(), loss.detach().numpy(), z.detach().numpy(), neutral.numpy()
    maps = f.o.indices("train", "shuffled")
    physical = f.in_physical_order(stages, maps)
    targets = None if anchors is None else tuple(f.physical(x, maps) for x in anchors)
    for output, d, controls in [(stages, mixed, anchors), (physical, bank, targets)]:
        err, derivative = f.review.verify_epoch(output, d, phase, cfg, controls)
        assert err < f.review.METRIC_TOL and derivative < f.review.GRAD_TOL
    wrong = f.in_physical_order(stages, maps[:, ::-1])
    with pytest.raises(ValueError, match="mismatch"):
        f.review.verify_epoch(wrong, bank, phase, cfg, targets)


def test_output_directory(tmp_path):
    assert f.workdirs(tmp_path) == (tmp_path / "players", tmp_path / "readouts")
    a = tmp_path / "a"
    a.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        f.workdirs(a)


def test_trained_outputs():
    if not f.o.FIT.is_file():
        pytest.skip("Pending training")
    result = json.loads(f.o.FIT.read_text())
    assert result["plan"]["protocol"] == f.o.PIN
    assert result["plan"]["source"] == f.source()
    assert result["plan"]["reference"] == f.digest(f.p.FIT)
    assert result["plan"]["prompts"] == f.digest(f.o.TOKENS)
    assert result["plan"]["questions"] == f.digest(f.o.PLAN)
    assert result["steps"] == 5040 and result["rows"] == 80640 and result["adapters"] == 18
    for key in ("", "physical_"):
        assert result[key + "error"] <= f.review.METRIC_TOL
        assert result[key + "gradient_error"] <= f.review.GRAD_TOL
