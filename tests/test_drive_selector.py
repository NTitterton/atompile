"""Check the two-drive selection game with synthetic choices and measured score rules."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from atompile import drive_choices as choices
from nanollm.rival import game
from nanollm.workshop import drive_fit as fit
from nanollm.workshop import drive_metrics as metrics
from nanollm.workshop import drive_selection as data
from nanollm.workshop import two_drives as d


def menu(i=0):
    codes = tuple(
        choices.ordered(
            choices.compact(dict(s8_mask=k, h16_mask=963, span=81.5, axial=-5.75, clock=5))
            for k in (0, 64, 963)
        )
    )
    sites = tuple(tuple(s.vector) for s in game.draw(3182, i, count=4))
    return data.Menu(f"matrix.{i}", codes, sites, ((1, 3, 4, 5), (16, 3, 7, 6), (0, 0, 3, 4)))


def test_question_has_only_the_individual_hardware_and_operating_conditions():
    m = menu()
    other = replace(m, id="secret", units=None)
    assert m.questions == other.questions
    for c, q in zip(m.codes, m.questions, strict=True):
        assert "secret" not in q and "matrix" not in q and "Options" not in q
        assert "81.500000" in q and "-5.750000" in q and "register 5 teeth" in q
        if json.loads(c)["s8_mask"] == 64:
            assert "S8 removed rows upper-\n" in q
        assert "H16 removed rows flank- flank+ upper- upper+ lower- lower+" in q
        assert q.endswith("Answer Yes or No.")
        site = choices.condition(asdict(game.Installation(*m.sites[0])), game.settings())
        assert f"{site[3]:.4f} {site[4]:.3f} {site[5]:.6f}" in q
    assert replace(m, codes=m.codes[:2], units=None).questions == m.questions[:2]
    assert menu(1).questions != m.questions


@pytest.mark.parametrize("bug", ["n", "duplicate", "order", "short", "units", "hits", "site"])
def test_inconsistent_groups(bug):
    m = menu()
    changes = dict(
        n=dict(codes=m.codes[1:], units=m.units),
        duplicate=dict(codes=m.codes + m.codes[:1]),
        order=dict(codes=m.codes[::-1]),
        short=dict(sites=m.sites[:3]),
        units=dict(units=(m.units[0][1:], *m.units[1:])),
        hits=dict(units=((0, 0, 8, 0), *m.units[1:])),
        site=dict(sites=(*m.sites[:3], m.sites[0])),
    )
    with pytest.raises(ValueError):
        replace(m, **changes[bug])


def test_cannot_put_test_outcomes_in_input_or_replace_prepared_data(tmp_path):
    m = menu()
    with pytest.raises(ValueError):
        data.book([m], deployment={})
    with pytest.raises(ValueError):
        data.book([replace(m, units=None)])
    data.materialize(tmp_path, [m])
    data.materialize(tmp_path, [m], verify=True)
    assert data.restore(tmp_path, "fit")[0] == [m]
    with pytest.raises(ValueError):
        data.materialize(tmp_path, [menu(1)])
    data.materialize(tmp_path, [replace(m, units=None)], deployment={})
    assert data.restore(tmp_path, "predict")[0] == [replace(m, units=None)]


def test_gradient_of_the_full_game_and_tester_sign():
    x = torch.tensor([-0.5, 0.5, 1.0], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0.2, 0.4, 0.1, 0.3], dtype=torch.float64).log().requires_grad_(True)
    table = torch.tensor(menu().units, dtype=x.dtype) / 16
    loss, tester, pay, penalty = fit.play(x, table, y, x.detach(), penalty=0.025, rate=2)
    p, q = x.detach().softmax(0), y.detach().softmax(0)
    assert torch.allclose(tester, y.detach() - 2 * p @ table)
    assert not tester.requires_grad and abs(penalty.item()) < 1e-14
    assert torch.allclose(pay, sum(p[i] * q[j] * table[i, j] for i in range(3) for j in range(4)))
    loss.backward()
    assert torch.allclose(x.grad, p * (pay.detach() - table @ q))
    assert y.grad is None
    assert (p @ table @ tester.softmax(0)) < pay
    assert torch.equal(fit.play(x, table, y, x, penalty=1, rate=0)[1], y)
    with pytest.raises(ValueError):
        fit.play(x, table[:, :3], y, x, penalty=1, rate=0)


def test_group_order_preserves_ties_and_matching_controls():
    a = menu()
    b = replace(menu(1), units=((0, 0, 0, 0),) * 3)
    assert fit.batches([a, b], 0, supervised=True) == [[0]]
    assert sorted(fit.batches([a, b], 0, supervised=False)[0]) == [0, 1]
    v = torch.tensor([[1, 4, 3, 2], [4, 1, 2, 3], [1, 1, 1, 1]], dtype=torch.float32)
    assert fit.target(v).tolist() == [0.5, 0.5, 0.0]


class Linear(torch.nn.Module):
    """Check optimizer logic and trajectory recovery without language model assets."""

    def __init__(self):
        super().__init__()
        self.x = torch.nn.Parameter(torch.zeros(3))

    def trained(self):
        return [self.x]

    def forward(self, hidden, lengths):
        return hidden @ self.x


class Cases:
    groups = [None] * 12

    @staticmethod
    def get(i, device):
        return torch.eye(3, device=device) * (i + 1), torch.tensor([10, 11, 12])


def test_match_trace_to_preupdate_policies_and_shuffled_menus():
    menus = [menu(i) for i in range(len(Cases.groups))]
    parent = model = Linear()
    states = Cases()

    def check():
        pass

    history, trace = {}, {}
    scores = {"base": [v.tolist() for v in fit.scores(model, states, check)]}
    anchor = None
    for phase in data.POLICIES[1:]:
        if phase != "supervised":
            model = copy.deepcopy(parent)
        history[phase], trace[phase] = fit.fit(model, states, menus, phase, check, anchor=anchor)
        readings = fit.scores(model, states, check)
        scores[phase] = [v.tolist() for v in readings]
        if phase == "supervised":
            anchor = readings
    assert trace["direct"][0] == trace["league"][0]
    assert scores["base"] != scores["supervised"] and scores["league"] != scores["direct"]
    assert metrics.training_summary(menus, scores)["cells"] == 12 * 3 * 4
    control = metrics.trace_replay(menus, scores, trace, history)
    assert control["league"]["tester_mean_peak"] > control["direct"]["tester_mean_peak"]
    assert control["supervised"]["updates"] == 6
    for phase in trace:
        assert control[phase]["max_mean_error"] < 2e-5
        damaged = copy.deepcopy(trace)
        damaged[phase][0][0][1][0] += 1
        with pytest.raises(ValueError):
            metrics.trace_replay(menus, scores, damaged, history)
    with pytest.raises(ValueError):
        fit.fit(model, states, menus, "league", check)


def test_chunks_never_split_a_menu():
    groups = [slice(i, i + 5) for i in range(0, 2500, 5)]
    seen = []
    for i, j in fit.chunks(groups):
        seen.extend(range(i, j))
        assert groups[j - 1].stop - groups[i].start <= fit.CHUNK
    assert seen == list(range(len(groups)))


def test_categorical_replay_and_ties():
    inputs = [replace(menu(i), units=None) for i in range(2)]
    p = {k: [[1.0, 1.0, 0.0], [1.0, 1.0, 2.0]] for k in data.POLICIES}
    q = copy.deepcopy(p)
    q["league"][0][1] += 0.01
    row = metrics.decisions(inputs, p, q)["league"]
    assert row["suffix"] == [0, 2] and row["changes"] == 1 and row["counts"] == [1, 0, 1]
    q["base"][1][0] = float("nan")
    with pytest.raises(ValueError):
        metrics.decisions(inputs, p, q)


def layout(n=48):
    inputs = [replace(menu(i), units=None) for i in range(n)]
    codes = inputs[0].codes
    roles = {"new": codes[0], "catalog": codes[1], "mount": codes[2], "known": codes[2]}
    doc = dict(
        options=list(codes),
        deployment=dict(machines=roles, fixed="known"),
        choices={k: dict(suffix=[int(k == "league")] * n, full=[0] * n) for k in data.POLICIES},
    )
    return inputs, doc


def test_selection_is_once_per_group_and_assignment_preserves_repetition():
    _, doc = layout(3)
    passed = np.zeros((3, 4, 3, 2), int)
    passed[0, :, 0] = 4
    passed[1:, :, 1] = 4
    doc["choices"]["league"]["suffix"] = [0, 1, 1]
    r = metrics.panel_report("test", passed, doc)
    check = r["policies"]["league"]
    assert check["complete"] == 12 and check["speed_passes"] == check["torque_passes"] == 48
    assert check["mean"] == 1.0 and check["reassigned"] == 5 / 9
    assert r["league_minus"]["supervised"]["delta"] == 2 / 3
    assert r["league_minus"]["supervised"]["better"] == 2
    assert r["full_block"]["league"]["changes"] == 2
    assert r["policies"]["fixed"]["assignment_advantage"] == 0
    assert r["policies"]["uniform"]["complete"] == 4
    assert r["league_minus"]["oracle"]["delta"] == 0


def test_match_independent_physical_rows_and_aliases():
    inputs, doc = layout()
    rows = []
    sites = [site for m in inputs for site in m.sites]
    for stage in d.PANELS:
        for j in range(d.settings()["analysis"]["panels"][stage][0]):
            site = asdict(game.Installation(*sites[j]))
            for i, c in enumerate(inputs[0].codes):
                rows.append(
                    dict(
                        stage=stage,
                        id=f"{stage}.{j:04}",
                        installation=site,
                        build=json.loads(c),
                        labels=[k for k, v in doc["deployment"]["machines"].items() if v == c],
                        speed_passed=4,
                        torque_passed=i,
                        passed=i + 4,
                        score=(i + 4) / 16,
                    )
                )
    tables = metrics.observations(rows[::-1], doc, inputs)
    assert tables["test"].shape == (48, 4, 3, 2)
    assert tables["refine"].shape == (6, 4, 3, 2)
    assert tables["endurance"].shape == (8, 4, 3, 2)
    for altered in [
        rows[1:],
        rows + rows[:1],
        [dict(rows[0], labels=[]), *rows[1:]],
        [dict(rows[0], score=0.75), *rows[1:]],
        [dict(rows[0], installation=rows[-1]["installation"]), *rows[1:]],
    ]:
        with pytest.raises(ValueError):
            metrics.observations(altered, doc, inputs)


def test_public_data_if_installed():
    source = Path("artifacts/experiments/two-drives")
    if not data.REPORT.exists() or not (source / "manifest.json").exists():
        pytest.skip("Complete after the measured Two Drives release")
    menus = data.from_archive(source)
    assert len(menus) == metrics.read(data.TRAIN)["training"]["menus"]
    report = metrics.evaluate(metrics.digest(d.SEAL), metrics.digest(data.SEAL), source=source)
    metrics.compare_lock(metrics.read(data.REPORT), report)


def test_cache_estimate_respects_menu_boundaries():
    class Codec:
        pad = 0

        @staticmethod
        def single(word):
            return 1 + data.WORDS.index(word)

        @staticmethod
        def render(s):
            return s

        @staticmethod
        def prompt(s):
            return [3] * (55 if s.count("\n") > 11 else 31)

        def encode(self, s):
            return self.prompt(s) + [self.single(s.split(" ")[-1].split(".")[-1])]

    # The stub assigns a fixed token to the question, never to the measured answer.
    short = menu()
    long = replace(short, sites=(*short.sites, *menu(1).sites), units=None)
    query = [short] * 48 + [long]
    result = fit.tokenize(query, Codec())
    assert len(result.groups) == 49 and result.counts["options"] == 147
    assert result.counts["retained"] == (144 * 32 + 3 * 64) * 2880 * 2
    assert result.ids.shape == (147, 64)
    assert result.counts["reading"] == [1, 2]

    class Broken(Codec):
        def encode(self, s):
            return [123]

    with pytest.raises(ValueError, match="boundary"):
        fit.tokenize([short], Broken())


def test_replay_refuses_other_installations(monkeypatch):
    m = menu()
    row = dict(
        stage="screen",
        id=m.id,
        decisions=["x"],
        installations={i: asdict(game.Installation(*x)) for i, x in enumerate(m.sites)},
        starts={c: [(1, 0, 1)] * 4 for c in m.codes},
    )
    monkeypatch.setattr(choices, "examples", lambda *args: iter([("q", row)]))
    with pytest.raises(ValueError, match="installations"):
        data.recovered(None, game.settings())
