"""Cross-check the matched training budgets and every extra answer position."""

import importlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

audit = importlib.import_module("nanollm.workshop.feedback_audit")
f, q = audit.driver, audit.q


def record():
    return audit.b.sweep.verify_file(audit.f.REPORT, q.grid.settings()["prior"]["fit"])


def test_bounds_are_for_the_informed_window():
    offsets = record()["run"]["prefix_plan"]["tokens"]["offsets"]
    loc = torch.tensor(offsets).repeat(3, 1)
    loc += q.WIDTH - 1 - int(loc.max())

    def batch(p):
        return SimpleNamespace(
            lengths=p,
            description=dict(
                width=q.WIDTH,
                offsets=offsets,
                positions=audit.b.a.stamp(p.tolist()),
                rows=len(p),
                tokens=int((p[:, -1] + 1).sum()),
            ),
        )

    assert audit.positions(batch(loc)).max() == 399
    for x in [loc + 1, loc - 400, loc.flip(1), loc.float()]:
        with pytest.raises(ValueError, match="positions"):
            audit.positions(batch(x))
    bad = loc.clone()
    bad[1, 1] += 1
    with pytest.raises(ValueError, match="positions"):
        audit.positions(batch(bad))


def test_changed_protocol_or_label_rejected():
    run = record()["run"]
    with pytest.raises(ValueError, match="Expected original"):
        f.inputs(None, "0" * 64, None, None)
    if not q.TOKENS.exists():
        pytest.skip("Awaiting informed token record")
    context = audit.b.sweep.verify_file(q.TOKENS, q.digest(q.TOKENS))
    plan = dict(
        {
            k: run[k]
            for k in (
                "training",
                "study",
                "feedback",
                "measurements",
                "targets",
                "predicted",
                "incumbent",
            )
        },
        protocol=q.grid.PIN,
        source=f.source(),
        prefix_plan=context,
        original=q.grid.settings()["prior"]["fit"],
    )
    assert audit.matching(plan)["run"] == run
    for key in ("targets", "feedback", "training", "incumbent", "protocol", "original", "source"):
        with pytest.raises(ValueError, match="Unmatched"):
            audit.matching(dict(plan, **{key: "0" * 64}))
    with pytest.raises(ValueError, match="Unmatched"):
        audit.matching(dict(plan, prefix_plan=dict(context, informed=False)))


def test_replay_has_same_order_and_counts():
    if not f.REPORT.exists():
        pytest.skip("Awaiting training")
    info = audit.b.sweep.verify_file(f.REPORT, q.digest(f.REPORT))
    run = info["run"]
    ctrl = audit.matching(run)
    assert info["audit"] == q.digest(q.Path(audit.__file__))
    assert info["objectives"] == q.digest(q.Path(audit.old.__file__))
    assert info["training_metrics"]["base"] == ctrl["training_metrics"]["base"]
    assert info["markers"] == q.digest(q.TOKENS)
    assert info["rows"] == 1024
    tokens = run["prefix_plan"]["tokens"]["tokens"]
    for name, check in info["checks"].items():
        assert check["max_mean_error"] < 1e-8
        assert check["steps"] == 1024 and check["examples"] == 16384 and check["games"] == 12288
        current = run["seeds"][name]["history"]
        previous = ctrl["run"]["seeds"][name]["history"]
        for role in ("supervised", "direct", "league"):
            for a, b in zip(current[role], previous[role], strict=True):
                assert a["tokens"] == tokens > b["tokens"]
                for key in ("order", "epoch", "examples", "updates"):
                    assert a[key] == b[key]
