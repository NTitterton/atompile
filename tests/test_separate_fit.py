"""Require the original training schedule and an independent attention probe."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import separate_fit as f  # noqa: E402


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
    assert result["version"] == "separate-fit-1"
    assert result["plan"]["probe"] == f.digest(f.o.PROBE)
    assert result["plan"]["comparison"] == f.digest(f.o.original.FIT)
    f.confirmed(result["plan"])
    assert result["plan"]["protocol"] == f.o.PIN
    assert result["plan"]["source"] == f.source()
    assert result["plan"]["reference"] == f.digest(f.p.FIT)
    assert result["plan"]["prompts"] == f.digest(f.o.TOKENS)
    assert result["plan"]["questions"] == f.digest(f.o.PLAN)
    assert result["steps"] == 5040 and result["rows"] == 80640 and result["adapters"] == 18
    for key in ("", "physical_"):
        assert result[key + "error"] <= f.review.METRIC_TOL
        assert result[key + "gradient_error"] <= f.review.GRAD_TOL


def test_old_context_cannot_start_training(tmp_path):
    prior = f.d.read(f.o.original.FIT, f.digest(f.o.original.FIT))["plan"]
    context = (prior, None, None, None, None)
    with pytest.raises(ValueError, match="36 layers"):
        f.train(tmp_path, context, None, reserve=10)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        f.confirmed(dict(prior, probe="d" * 64))


def test_stages_reset_both_roles(monkeypatch, tmp_path):
    log = []
    pair = []

    def allocated(net, codec):
        item = object()
        pair.append(item)
        return item

    def load(home, saved, models):
        assert tuple(pair) == models
        assert saved == "supervised" and home == f.run.folder(tmp_path, 27010171, "supervised")
        log.append("reset")

    class Scores:
        def cuda(self):
            return "anchor"

    def train(root, scores, job, seed, phase, models, states, table, base, check, cfg, anchors):
        assert models == tuple(pair)
        assert anchors == (None if phase == "supervised" else ("anchor", "canonical"))
        log.append(phase)
        return phase

    monkeypatch.setattr(f.enc, "Player", allocated)
    monkeypatch.setattr(f.run, "load_pair", load)
    monkeypatch.setattr(f.run, "train_phase", train)
    monkeypatch.setattr(f.fit.fit, "reader", lambda path: {"pair": Scores()})
    with torch.random.fork_rng(devices=[]):
        result = f.stages(
            tmp_path, None, None, 27010171, None, None, None, None, None, "canonical", None, {}
        )
    assert result == {v: v for v in f.p.STAGES} and len(pair) == 2
    assert log == ["supervised", "reset", "fixed", "reset", "league"]
