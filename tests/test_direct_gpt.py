"""Exercise routing and padding with no GPU, model, held-out labels or real adapter."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
g = pytest.importorskip("nanollm.workshop.direct_gpt")


def test_pad():
    x = torch.arange(256).reshape(4, 64).numpy()
    t = SimpleNamespace(ids=x, positions=x[:, :1])
    ids, loc = g.padded(t, 0, 4)
    assert ids.shape == (8, 64) and loc.shape == (8, 1)
    assert torch.equal(ids[:4], ids[4:])
    assert torch.equal(ids[:, :1], loc)
    for a, b in [(-1, 2), (0, 1), (0, 5), (2, 4)]:
        with pytest.raises(ValueError):
            g.padded(t, a, b)


def test_routing(monkeypatch):
    """An empty group between two occupied groups must not move any route."""

    class Fake(torch.nn.Module):
        count = 6
        group_size = 2
        limit = 7.0
        alpha = 1.702
        right = torch.arange(1, 7)

        def __init__(self):
            super().__init__()
            generator = torch.Generator().manual_seed(77)
            for name, n, m in [("gate_up_proj", 4, 6), ("down_proj", 3, 4)]:
                setattr(self, name + "_blocks", torch.randn(self.count, n, m, generator=generator))
                setattr(self, name + "_scales", torch.ones(self.count))
                setattr(self, name + "_bias", torch.randn(self.count, m, generator=generator))

        def forward(self, x, ids, weights):
            return g.blocks.Streamed.forward(self, x, ids, weights)

    def mm(x, table, offs):
        start = 0
        answer = []
        for j, n in enumerate(offs.tolist()):
            answer.append(x[start:n] @ table[j])
            start = n
        assert start == len(x)
        return torch.cat(answer)

    monkeypatch.setattr(g.blocks.packed, "unpack", lambda v, scale: v.clone())
    monkeypatch.setattr(g.F, "grouped_mm", mm, raising=False)
    m = Fake()
    net = g.Expanded(m)
    values = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 5
    which = torch.tensor([[1, 4], [1, 0], [4, 0], [1, 5]])
    weights = torch.tensor([[0.1, 0.9]] * 4)
    with pytest.raises(RuntimeError):
        net(values, which, weights)
    with torch.no_grad():
        assert torch.equal(net(values, which, weights), m(values, which, weights))
        assert net.checked
        net.checked = False
        net.projections[-1][1].add_(1.0)
        with pytest.raises(ValueError, match="disagree"):
            net(values, which, weights)


def test_paths(tmp_path):
    cfg = g.d.settings()
    root = tmp_path / "models"
    preserve = root / "preserve-players"
    paths = {}
    pins = {}
    for family, role, seed in cfg["groups"].values():
        for phase in g.d.PHASES:
            for num in map(str, range(seed, seed + 3)):
                relative = f"{family}/{role}/{phase}/{num}"
                if family == "preserve":
                    if phase == "fixed":
                        directory = preserve / phase / num
                    elif int(num) == 2731503:
                        directory = preserve if phase == "league" else preserve / phase
                    else:
                        directory = preserve / num / phase
                    path = directory / "adapter_model.safetensors"
                elif phase == "supervised":
                    path = root / (family + "-players") / f"{num}-{phase}" / (role + ".safetensors")
                else:
                    path = (
                        root
                        / (family + "-players")
                        / role
                        / phase
                        / num
                        / "adapter_model.safetensors"
                    )
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(relative)
                paths[relative] = path
                pins[relative] = g.digest(path)
    found = set()
    for k in cfg["groups"]:
        found.update(g.bind(cfg, dict(weights=pins), k, root, preserve).values())
    assert found == set(paths.values()) and len(found) == 63
    for key in list(pins):
        pins[key] = "0" * 64
    with pytest.raises(ValueError):
        g.bind(cfg, dict(weights=pins), "preserve", root, preserve)
    assert "gpt" in g.implementation()
