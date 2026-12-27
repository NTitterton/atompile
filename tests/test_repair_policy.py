"""On-policy causal sampling and numerical consistency on CPU."""

import copy

import pytest
import torch

from nanollm.workshop import generate, head, onpolicy, study

pytest.importorskip("transformers")
from test_program_training import setup


def rehearsal():
    _, _, lengths, h, editor = setup()
    weights = copy.deepcopy(editor.weights())
    h = h.repeat_interleave(4, dim=0)
    counts = (lengths - 5).repeat_interleave(4)
    names = ["trial"] * 3
    probabilities = []
    actions = []
    for field in range(6):
        p = generate.policy_field(
            editor, {"trial": weights}, names, 4, h, counts, field, 1.0, lambda: None
        )
        probabilities.append(p)
        actions.append(generate.draw(p, seed=9274, step=2, field=field))
    tape = generate.Tape(h, counts, torch.stack(actions, dim=1), torch.stack(probabilities, dim=1))
    return tape, editor, weights


def test_independent_rollouts_and_compact_state():
    tape, _, _ = rehearsal()
    assert len(set(tape.codes)) > 3
    for i, n in enumerate(tape.lengths):
        tape.hidden[i, n : n + 5] += i
    small = onpolicy.compact(tape, 4)
    recovered = onpolicy.expand(small, 4)
    assert recovered.codes == tape.codes and torch.equal(recovered.hidden, tape.hidden)
    tape.hidden[1, 0] += 1
    with pytest.raises(ValueError, match="parent"):
        onpolicy.compact(tape, 4)
    tape.choices[0, 0] = 9
    with pytest.raises(ValueError):
        tape.validate()


def test_gradient_replay_and_optimizer():
    tape, editor, initial = rehearsal()
    returns = torch.tensor(
        [[0.0, -0.02, 0.4, 0.3], [-0.025, 0.8, 0.65, 0.8], [0.02, 0.03, 0.04, 0.6]]
    )
    results, updated, states = onpolicy.learn(
        editor, tape, initial, initial, None, 0, returns, [0, 3, 6], lambda: None
    )
    assert results["norm"] > 0 and abs(results["kl"]) < 1e-6
    assert results["largest_action_log_difference"] < 1e-5
    assert all(not torch.equal(initial[k], v) for k, v in updated.items() if k.endswith(".B"))
    optimizer = onpolicy.supervised.optimize_for(editor, study.settings()["league"])
    onpolicy.unpack_optimizer(editor, optimizer, states, 1)
    assert all(
        torch.equal(x, states[k]) for k, x in onpolicy.pack_optimizer(editor, optimizer).items()
    )
    with pytest.raises(ValueError, match="optimizer"):
        onpolicy.unpack_optimizer(editor, optimizer, states, 2)
    with pytest.raises(ValueError, match="probabilities disagree"):
        onpolicy.learn(editor, tape, initial, updated, states, 1, returns, [0, 3, 6], lambda: None)


def test_strict_distribution_and_greedy():
    tape, _, _ = rehearsal()
    v = tape.probabilities[:, 0]
    assert torch.equal(generate.draw(v, seed=None, step=0, field=0), v.argmax(1))
    with pytest.raises(ValueError):
        generate.draw(v / 2, seed=0, step=0, field=0)
    tape.probabilities[0, 1, 12] = 0.01
    with pytest.raises(ValueError):
        tape.validate()


def test_kv_fork_uses_correct_parent_and_step():
    hist = generate.History()
    x = torch.zeros(4, 1, 6)
    a = torch.arange(12).view(2, 1, 6, 1).float()
    hist.keep(0, 0, (a, a + 1))
    lengths = torch.tensor([2, 3])
    first = hist.extend(0, 0, x, lengths, 2, 1)
    t = torch.arange(4).view(4, 1, 1, 1).float() + 100
    first.update(t, t + 2, 0)
    hist.finish(0, first)
    with pytest.raises(ValueError):
        hist.extend(0, 0, x, lengths, 2, 1)
    second = hist.extend(0, 0, x, lengths, 2, 2)
    result = second.update(t + 10, t + 12, 0)
    for i in range(4):
        end = lengths[i // 2]
        assert torch.equal(result[0][i, :, :end], a[i // 2, :, :end])
        assert result[0][i, 0, end, 0] == 100 + i and result[1][i, 0, end, 0] == 102 + i
        assert result[0][i, 0, end + 1, 0] == 110 + i
    assert torch.equal(hist.prefix[0, 0][0], a)


def test_suffix_probabilities_are_field_specific():
    mask = head.field_mask("cpu")
    assert all(mask[i].sum() > 1 for i in range(6))
    assert mask[1, 59] and not mask[0, 59] and not mask[5, 59]


def test_matched_session_replay_and_recovery(tmp_path, monkeypatch):
    """Two real optimizer steps on a tiny decoder and synthetic failed launches."""
    from concurrent.futures import ThreadPoolExecutor

    from nanollm.rival import game, league
    from nanollm.workshop import contest

    plan = copy.deepcopy(study.settings())
    plan["league"].update(rounds=2, lanes=3)
    source = copy.deepcopy(game.settings())
    source["design"]["start"] = source["design"]["start"][:3]
    monkeypatch.setattr(game, "settings", lambda: source)
    monkeypatch.setattr(study, "settings", lambda: plan)
    _, _, lengths, hidden, editor = setup()
    monkeypatch.setattr(head, "build", lambda *args: editor)
    root = tmp_path / "arena"
    root.mkdir()
    anchor = tmp_path / "anchor.safetensors"
    editor.checkpoint(anchor)

    def abort(*args):
        return dict(
            status="unseated",
            steps=0,
            reason="test",
            accurate=False,
            admissible=False,
            failed=["unseated"],
            utility=-1.0,
            credit=0.0,
        )

    monkeypatch.setattr(game, "launch", abort)

    def sample(net, codec, check, prompts, names, factors, *, draws, seed, step, temperature, log):
        assert len(prompts) == len(names) == 3 and draws == 4
        states = hidden.repeat_interleave(draws, dim=0)
        counts = (lengths - 5).repeat_interleave(draws)
        tables = []
        choices = []
        for field in range(6):
            p = generate.policy_field(
                editor, factors, names, draws, states, counts, field, temperature, check
            )
            tables.append(p)
            choices.append(generate.draw(p, seed=seed, step=step, field=field))
        return generate.Tape(states, counts, torch.stack(choices, 1), torch.stack(tables, 1))

    monkeypatch.setattr(generate, "generate", sample)
    kw = dict(net=True, codec=True, check=lambda **kwargs: None, reserve=1)
    with ThreadPoolExecutor(2) as pool:
        assert contest.train(root, anchor, pool=pool, limit=1, **kw) is None
        assert not (root / "league.json").exists()
        note = contest.train(root, anchor, pool=pool, **kw)
        assert note["launches"] == 120 and len(note["rounds"]) == 2
        assert all(r["outcomes"]["promoted"] == 0 for r in note["rounds"])
        assert note["rounds"][1]["designer"]["kl"] > 0
        monkeypatch.setattr(game, "launch", lambda *args: pytest.fail("repeated launch"))
        monkeypatch.setattr(generate, "generate", lambda *args, **kw: pytest.fail("resampled"))
        assert note == contest.train(root, anchor, pool=pool, **kw)
    assert contest.train(root, anchor) == note
    assert contest.train(root, anchor, recompute=True, **kw) == note
    move_file = root / "round-000" / "proposal.json.gz"
    current = league.restore(move_file)
    current["codes"][0] = "000" * 6
    with pytest.raises(ValueError, match="conditional draw"):
        contest.replay_choices(current, 0)
    current["probabilities"][0][0][12] = 0.1
    with pytest.raises(ValueError, match="grammar"):
        contest.replay_choices(current, 0)
    move_file.write_bytes(b"different")
    with pytest.raises(ValueError, match="Changed rollout"):
        contest.train(root, anchor)


def test_promotion_order_and_independent_sibling_advantages(monkeypatch):
    from nanollm.workshop import contest

    monkeypatch.setattr(contest, "cfg", lambda: dict(children=4, lanes=2))
    parents = ["a", "b"]
    children = list("cdefghij")
    assert contest.promote(parents, children, [0, 3]) == ["a", "i"]
    monkeypatch.setattr(contest.g, "grade", lambda r, training: r)
    pay, status, winners = contest.slot_rewards(
        [0.2, 0.5], children, [0.2, 0.2, 0.2, 0.1, 0.3, 0.7, 0.8, 0.1]
    )
    assert winners == [0, 3] and status == [0.2, 0.5]
    assert pay.shape == (2, 4)
    assert onpolicy.advantages(pay)[1, 2].item() == pytest.approx(0.8 - (0.3 + 0.7 + 0.1) / 3)
