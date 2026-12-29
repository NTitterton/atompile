"""Check role routing, original study identities and the fixed model roster."""

from __future__ import annotations

import pytest
import torch

from nanollm.workshop import practice_model as p

a = p.api


def test_execute():
    class Fake:
        current = 0

        def use(self, k):
            assert k == self.current + 1
            self.current = k

        def __call__(self, hidden, lengths):
            assert len(hidden) == len(lengths) == 1
            assert lengths.item() == int(hidden.item()) + 1
            return torch.arange(14).view(1, 14).float() + 100 * self.current + hidden

    calls = []
    states = p.fit.States(torch.arange(3), torch.arange(1, 4))
    out = p.execute(Fake(), states, lambda force=False: calls.append(force), a.POLICIES.index)
    assert calls == [True, False, False, False] * 28
    assert tuple(out) == a.POLICIES
    for j, k in enumerate(out):
        assert out[k] == [[float(100 * j + i + h) for h in range(6)] for i in range(3)]


@pytest.mark.parametrize("bad", [(14, torch.bfloat16), (6, torch.float32), (14, torch.float64)])
def test_wrong_logits(bad):
    states = p.fit.States(torch.arange(1), torch.ones(1))
    with pytest.raises(ValueError):
        p.execute(lambda *_: torch.ones((1, bad[0]), dtype=bad[1]), states, lambda **kw: None, None)


def test_model_receipts():
    seen = set()
    for name in ("shims", "rebuild", "sector"):
        paths = p.mounts.adapter_hashes(p.b.report(name + "-fit"))
        for seed in a.SEEDS:
            for role in a.ROLES:
                seen.add(paths[p.fit.name(seed, role)])
    assert len(seen) == 27
    assert p.source()[p.__name__] == p.digest(p.Path(p.__file__))


def test_previous_predictions():
    rows = a.questions()
    # Populate just the previously published decisions and use zeros elsewhere.
    values = {key: [[0.0] * 6 for _ in rows] for key in a.POLICIES}
    pool = {q["id"]: q for q in p.b.recover(a.s.RECEIPT)}
    sources = p.b.sector.read(p.b.sector.MOVES)["test"]
    ids = [q["id"] for q in sources]
    lookup = {
        "mount": ("shims", "shims", "scores"),
        "repair": ("rebuild", "rebuild", "observed"),
        "exchange": ("sectors", "sector", "ordered"),
    }
    scripts = {e: p.b.report(name + "-choices") for e, (_, name, _) in lookup.items()}
    for j, q in enumerate(rows):
        e = q["event"]
        if e not in lookup or q["view"] == "rotated" and e != "exchange":
            continue
        family, _, key = lookup[e]
        source = pool[q["id"]]["data"]["source"]
        if e == "exchange":
            idx = ids.index(source)
            key = "ordered" if j < 384 else "relabelled"
            assert q["prompt"] == p.b.sectors.prompt(p.b.sectors.observe(sources[idx]), key)
        else:
            idx = int(source.removeprefix("test."))
        for local, v in scripts[e][key]["logits"].items():
            if not local.endswith("-tester"):
                policy = "base" if local == "base" else family + "." + local
                values[policy][j] = v[idx][:6]
    data = dict(ids=[[q["view"], q["id"]] for q in rows], scores=values)
    stamp = dict(torch=str(torch.__version__), cuda=torch.version.cuda, sha256="a" * 64)
    note = p.receipt(rows, data, {}, {}, stamp)
    assert note["count"] == 18816 and note["logits"] == 112896
    assert sum(v["decisions"] for v in note["previous"].values()) == 1920
    assert all(v["different_scores"] == 0 for v in note["previous"].values())
    # A changed launch batch is reported. A changed score at identical batch fails.
    for event, required in (("mount", False), ("repair", True), ("exchange", True)):
        idx = next(j for j, q in enumerate(rows) if q["event"] == event)
        old = values["base"][idx][0]
        values["base"][idx][0] = -1000.0
        if required:
            with pytest.raises(ValueError):
                p.matched(rows, values)
        else:
            assert p.matched(rows, values)["mount.original"]["different_scores"] == 1
        values["base"][idx][0] = old
