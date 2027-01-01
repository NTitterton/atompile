"""The save format and grouped model replay must agree with the CPU reader."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
from nanollm.workshop import brake_players as g  # noqa: E402

c, p = g.game, g.p


def test_order_and_sizes(tmp_path):
    assert list(g.sequence(False)) == [("train", i) for i in range(5)] + [
        ("test", 0),
        ("test", 1),
        ("repeat", 0),
    ]
    assert g.sequence(True) == (("repeat", 0), ("test", 1), ("test", 0))
    assert max(n for a in p.PARTS.values() for n in a) * c.COUNT * 4 + 8192 < g.BLOCK_BYTES
    for phase in ("train", "other"):
        with pytest.raises(ValueError):
            g.paths(tmp_path, phase, 0, True)
    left = g.paths(tmp_path, "test", 1, False)
    right = g.paths(tmp_path, "test", 1, True)
    assert left[0] == right[0] and left[1] != right[1]


def records(root):
    rng = np.random.default_rng(710)
    arrays = {k: rng.normal(size=(p.TRAIN, 32)).astype(np.float32) for k in p.names()}

    def write(path, name, array):
        path.parent.mkdir(exist_ok=True)
        pin = g.run.prior.write_tensor(path, {name: torch.from_numpy(array)})
        assert c.tensor_hash(name, array) == pin
        return pin

    base = write(root / "base.safetensors", "base", np.tile(arrays["base"], (1, 2)))
    seeds = {}
    for seed in p.SEEDS:
        stages = {}
        for phase in p.STAGES:
            v = np.hstack([arrays[f"{r}-{phase}-{seed}"] for r in p.ROLES])
            path = g.run.folder(root, seed, phase) / "result.safetensors"
            stages[phase] = dict(result=write(path, "pair", v))
        seeds[str(seed)] = stages
    return arrays, dict(run=dict(job=dict(neutral=base), seeds=seeds))


def test_original_training_scores(tmp_path):
    arrays, training = records(tmp_path)
    assert len(c.check_training(training, arrays)) == 9
    for i, sl in enumerate(p.sections("train")):
        data = {k: torch.tensor(v[sl]) for k, v in arrays.items()}
        g.verify_training(i, tmp_path, training, data)
    label = "designer-league-" + str(p.SEEDS[1])
    data[label][0, 1] += 1
    with pytest.raises(ValueError, match="Different training"):
        g.verify_training(i, tmp_path, training, data)
    arrays[label][0, 1] += 1
    with pytest.raises(ValueError, match="Adapter scores"):
        c.check_training(training, arrays)
    arrays["base"][0, 1] += 1
    with pytest.raises(ValueError, match="Base scores"):
        c.check_training(training, arrays)


def test_replay_checks(monkeypatch):
    monkeypatch.setattr(c, "check_training", lambda fit, scores: True)
    monkeypatch.setattr(c, "unpack", lambda raw, mode: None)
    archive = {c.key(*part): {} for part in c.ALL}
    phases = [[], []]
    job = dict(plan="example")
    prompts = dict(groups={k: {str(i): [k, i] for i in range(len(a))} for k, a in p.PARTS.items()})
    fit = dict(run={"job": {"activation": {str(i): "2" * 64 for i in range(5)}}})
    for rev in (False, True):
        for split, j in g.sequence(rev):
            phases[int(rev)].append(
                dict(
                    job=job,
                    case=split,
                    part=j,
                    order=list(p.names(rev)),
                    scores=p.d.stamp({}),
                    tensor="a" * 64,
                    prefix=dict(plan=[split, j], sha256="2" * 64),
                )
            )

    def check():
        return c.validate_runs(job, phases, archive, prompts, fit)

    assert check()
    phases[1][0]["prefix"]["sha256"] = "a" * 64
    with pytest.raises(ValueError):
        check()
    phases[1][0]["prefix"]["sha256"] = "2" * 64
    phases[1][0]["order"].reverse()
    with pytest.raises(ValueError):
        check()
    phases[1][0]["order"].reverse()
    phases[0][0]["prefix"]["sha256"] = "5" * 64
    with pytest.raises(ValueError):
        check()
