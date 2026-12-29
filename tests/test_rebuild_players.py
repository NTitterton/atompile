"""Small CPU checks for the Rebuild training and prediction paths."""

import hashlib
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.encode import save
from nanollm.workshop import rebuild as r
from nanollm.workshop import rebuild_fit as p
from nanollm.workshop import rebuild_inputs as data


class Codec:
    pad = 0
    revision = "fake"

    def single(self, w):
        return ord(w)

    def render(self, q):
        return q + "\n"

    def encode(self, q):
        text, _, last = q.rpartition("\n")
        return [1, 2, 3] + ([ord(last)] if last else [])

    def prompt(self, q):
        return self.encode(self.render(q))


def observations(n=2):
    return [
        (asdict(x), [0, 1, 0, 0, 0, 1, 1, 0] if i else [1] * 8)
        for i, x in enumerate(r.sites()["test"][:n])
    ]


def training(n=36):
    rows = []
    rng = np.random.default_rng(128)
    for i, s in enumerate(r.sites()["train"][:n]):
        labels = [dict(passed=v, work=0.0) for v in rng.integers(0, 2, (7, 8)).tolist()]
        if r.menu(s)[1] == r.menu(s)[2]:
            labels[2] = labels[1]
        rows.append(data.game_row("train", i, s, labels[0], labels))
    return rows


def test_tokenization(monkeypatch):
    points = observations(4)
    vocab = Codec()
    x = p.tokenize(points, vocab)
    assert x.ids.shape == (4, 384)
    assert x.lengths.tolist() == [3] * 4
    assert not x.ids[:, 3:].count_nonzero()
    for bad in ([], points * 2, points * 400):
        with pytest.raises(ValueError):
            p.tokenize(bad, vocab)
    monkeypatch.setattr(vocab, "single", lambda k: 1)
    with pytest.raises(ValueError, match="vocabulary"):
        p.tokenize(points, vocab)
    bad = Codec()
    monkeypatch.setattr(bad, "prompt", lambda q: [1, 2, 0])
    with pytest.raises(ValueError, match="boundary"):
        p.tokenize(points, bad)
    monkeypatch.setattr(bad, "prompt", lambda q: [1] * 385)
    with pytest.raises(ValueError, match="length"):
        p.tokenize(points, bad)


def test_observation_plan(monkeypatch):
    monkeypatch.setattr(p, "encoder", lambda ck: (Codec(), "hash"))
    points = observations(384)
    observed, swapped = [p.prepare(points, None, m)[2] for m in p.MODES]
    assert observed["observations"] == fingerprint(points)
    assert swapped["observations"] == fingerprint([(x, p.game.swap(b)) for x, b in points])
    for info in (observed, swapped):
        assert info["microbatch"] == info["final_batch"] == 1
        assert info["tokens"]["rows"] == 384
        assert info["tokens"]["bytes"] == 384 * 384 * 2880 * 2
    for mode in ("test", "train", "refine", "typo"):
        with pytest.raises(ValueError):
            p.prepare(points, None, mode)


def test_binary_binding():
    t = torch.zeros((5, 9), dtype=torch.bfloat16)
    assert p.raw_digest(t) == hashlib.sha256(bytes(90)).hexdigest()
    t[0, 1] = 1
    assert p.raw_digest(t) != hashlib.sha256(bytes(90)).hexdigest()
    for bad in (t.float(), t.T):
        with pytest.raises(ValueError):
            p.raw_digest(bad)


def test_training_objective(monkeypatch):
    rows = training()
    with pytest.raises(ValueError, match="1,408"):
        p.verdicts(rows)
    monkeypatch.setattr(p.game, "SOURCES", p.game.SOURCES[: len(rows)])
    b = p.verdicts(rows)
    assert b.shape == (len(rows), 6, 8)
    assert np.array_equal(
        p.fit.payoffs(torch.tensor(b)).numpy(), np.stack([p.game.matrix(q) for q in rows])
    )
    for row in rows:
        scores = np.array(row["score"])
        assert np.allclose(p.game.matrix(row).mean(1), np.maximum(scores[1:], scores[0]))
    rows[0]["stage"] = "screen"
    with pytest.raises(ValueError):
        p.verdicts(rows)


class Dummy:
    def __init__(self, *args):
        self.value = 0

    def use(self, weights):
        self.value = weights

    def __call__(self, h, lens):
        assert len(h) == len(lens) == 1
        return h + self.value * torch.arange(14)


def test_final_batch_always_one(monkeypatch):
    monkeypatch.setattr(p.fit, "Player", Dummy)
    tensors = p.fit.States(torch.randn(6, 14), torch.arange(6))
    check = Mock()
    lookup = Mock(return_value=1)
    out = p.one_at_a_time(None, None, tensors, check, lookup)
    logits, actions = p.audit.decisions(out, 6)
    assert len(logits) == len(actions) == 13
    assert check.call_count == 13 * 7
    assert lookup.call_count == 12
    assert torch.equal(out["base"], tensors.x)
    for seed in p.seeds():
        assert actions[f"{seed}-tester"] == [7] * 6
        for role in p.fit.POLICIES:
            width = 8 if role == "tester" else 6
            assert out[f"{seed}-{role}"].shape == (6, width)


def test_require_fitted_weights(tmp_path):
    folder = tmp_path / "3"
    folder.mkdir()
    path = folder / "league.safetensors"
    save({"x": torch.tensor(1.0)}, path)
    read = p.factors(tmp_path, dict(seeds={"3": dict(files={path.name: digest(path)})}))
    assert read(3, "league")["x"].item() == 1.0
    save({"x": torch.tensor(2.0)}, path)
    with pytest.raises(ValueError, match="adapter"):
        read(3, "league")


def test_predicted_actions_and_swaps(tmp_path, monkeypatch):
    draws = observations()
    rows = training()
    monkeypatch.setattr(p, "encoder", lambda ck: (Codec(), "hash"))
    monkeypatch.setitem(p.game.STAGES, "screen", 2)
    monkeypatch.setattr(data, "proposed", lambda: dict(protocol=r.PIN))
    monkeypatch.setattr(r, "FIT", tmp_path / "train.json")
    atomic_json(r.FIT, dict(run=dict(games=fingerprint(rows), source=p.source())))

    def write(mode, changed=1):
        file = tmp_path / (mode + ".safetensors")
        meta = tmp_path / (mode + ".json")
        s = {"base": torch.zeros(2, 14)}
        for k in p.fit.POLICIES:
            for i in p.seeds():
                s[p.fit.name(i, k)] = torch.zeros(2, 8 if k == "tester" else 6)
        # The tester chooses digit 7 after subtracting the frozen baseline.
        s["base"][:, 13] = -1.0
        if mode == "swapped":
            s[p.fit.name(p.seeds()[0], "league")][changed, 3] = 1.0
        save(s, file)
        _, _, plan = p.prepare(draws, None, mode)
        atomic_json(
            meta,
            dict(
                **data.proposed(),
                observations=fingerprint(draws),
                source=p.source(),
                prefix=dict(plan=plan),
                scores=digest(file),
            ),
        )

    for mode in p.MODES:
        write(mode)
    good = p.proposal(tmp_path, rows, draws, None)
    assert good["unchanged_feedback"] == [0]
    assert good["observed"]["choices"]["2731503-tester"] == [7, 7]
    assert good["observed"]["choices"]["2731503-league"] == [0, 0]
    assert good["swapped"]["choices"]["2731503-league"] == [0, 3]
    with pytest.raises(ValueError):
        p.proposal(tmp_path, rows[::-1], draws, None)
    with pytest.raises(ValueError):
        p.proposal(tmp_path, rows, draws[::-1], None)
    write("swapped", changed=0)
    with pytest.raises(ValueError, match="Identical"):
        p.proposal(tmp_path, rows, draws, None)
    (tmp_path / "observed.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="prediction"):
        p.proposal(tmp_path, rows, draws, None)


class LinearHarness(torch.nn.Module):
    """A CPU fixture for the optimizer, file binding and independent trace replay."""

    def __init__(self, *args):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros((12, 14)))

    def trained(self):
        return [self.w]

    def weights(self):
        return {"w": self.w.detach().clone()}

    def use(self, saved):
        with torch.no_grad():
            self.w.copy_(saved["w"])

    def forward(self, x, lengths):
        return x @ self.w


def test_fit_and_audit(tmp_path, monkeypatch):
    """Exercise all optimizer forks and the restart path without a base model."""
    from contextlib import nullcontext

    rows = training(40)
    monkeypatch.setattr(p.game, "SOURCES", p.game.SOURCES[: len(rows)])
    monkeypatch.setitem(p.game.STAGES, "train", len(rows))
    monkeypatch.setattr(p, "encoder", lambda ck: (Codec(), "hash"))
    monkeypatch.setattr(p.fit, "Player", LinearHarness)
    monkeypatch.setattr(p.fit, "PARAMETERS", 12 * 14)
    monkeypatch.setattr(p.audit.drive_package, "shapes", lambda: {"w": (12, 14)})
    monkeypatch.setattr(p.blocks, "stats", lambda: {})
    monkeypatch.setattr(p.blocks, "Guard", lambda **kw: nullcontext(Mock()))
    monkeypatch.setattr(p.blocks, "Weights", lambda folder: None)
    monkeypatch.setattr(p.backbone, "checkpoint", lambda *a: None)
    monkeypatch.setattr(data, "binding", lambda: dict(protocol="dummy", schedule={}, training="00"))
    monkeypatch.setattr(p.cache, "budget", lambda *a: None)

    def emit(net, tokens, plan, check):
        x = torch.randn((len(rows), 12), generator=torch.Generator().manual_seed(7))
        return p.fit.States(x, tokens.lengths), dict(plan=plan, sha256="fixture")

    monkeypatch.setattr(p, "features", emit)
    p.train(tmp_path, rows, None)
    folder = tmp_path / "models"
    result = p.audit_fit(folder, rows, None)
    assert result["rows"] == len(rows)
    assert len(result["training_metrics"]) == 13
    assert result["run"]["prefix_plan"]["tokens"]["rows"] == len(rows)
    for v in result["checks"].values():
        assert v["games"] == len(rows) * 12
        assert v["max_mean_error"] < 2e-6
    with pytest.raises(FileExistsError):
        p.train(tmp_path, rows, None)

    # A process interrupted after its last seed can rebuild the run record.
    (folder / "fit.json").rename(folder / "previous.json")
    monkeypatch.setattr(p.fit, "optimize", lambda *a, **kw: pytest.fail("retrained"))
    p.train(tmp_path, rows, None)
    assert p.audit_fit(folder, rows, None)["checks"] == result["checks"]
    rows[-1]["work"][6] += 1
    with pytest.raises(ValueError):
        p.audit_fit(folder, rows, None)
    rows[-1]["work"][6] -= 1
    (folder / "2731503" / "tester.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError):
        p.audit_fit(folder, rows, None)


def test_prefix_cache_and_damage(tmp_path, monkeypatch):
    from contextlib import nullcontext

    draws = observations(4)
    monkeypatch.setattr(p, "training_drafts", lambda root: draws)
    monkeypatch.setattr(p, "encoder", lambda ck: (Codec(), "id"))
    monkeypatch.setitem(p.game.STAGES, "train", len(draws))
    monkeypatch.setattr(p.blocks, "Guard", lambda **kw: nullcontext(Mock()))
    monkeypatch.setattr(p.blocks, "Weights", lambda folder: None)
    monkeypatch.setattr(p.backbone, "checkpoint", lambda *a: None)
    monkeypatch.setattr(p.cache, "budget", lambda *a: None)

    def extract(net, tokens, plan, check):
        x = torch.zeros(len(draws), p.prefix.WIDTH, p.prefix.DEPTH, dtype=torch.bfloat16)
        return x, dict(
            plan=plan, torch=str(torch.__version__), cuda=torch.version.cuda, sha256=p.raw_digest(x)
        )

    monkeypatch.setattr(p, "extract", extract)
    folder = tmp_path / "training"
    note = p.precompute(folder, None, None)
    assert note["plan"]["microbatch"] == 1
    assert note["plan"]["final_batch"] == 16
    assert p.precompute(folder, None, None, verify=True) == note
    with pytest.raises(FileExistsError):
        p.precompute(folder, None, None)
    with pytest.raises(ValueError):
        p.read_cache(folder, dict(note["plan"], mode="swapped"))
    draws[0][1][0] = 0
    with pytest.raises(ValueError):
        p.precompute(folder, None, None, verify=True)
    draws[0][1][0] = 1
    path = folder / "prefix.json"
    state = p.fit.read(path)
    state["run"]["sha256"] = "bad"
    atomic_json(path, state)
    with pytest.raises(ValueError, match="encoder"):
        p.precompute(folder, None, None, verify=True)
    state["run"]["sha256"] = note["sha256"]
    atomic_json(path, state)
    with pytest.raises(ValueError):
        (folder / "prefix.safetensors").write_bytes(b"damaged")
        p.precompute(folder, None, None, verify=True)
