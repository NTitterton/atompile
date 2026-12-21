"""No model downloads. Exercise the full stress interface and an instrumented toy decoder."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from atompile.tasks import Example
from nanollm.posttrain import moving_arena, progress
from nanollm.posttrain.adapter import SparseLoRA
from nanollm.posttrain.arena import GEAR_ACTIONS, details
from nanollm.posttrain.boundaries import Dataset, prepare
from nanollm.posttrain.decoder import Decoder, LoRAConfig
from nanollm.posttrain.encode import ACTION_ID, ACTIONS
from nanollm.posttrain.learn import Referee
from nanollm.posttrain.optimize import Engine
from nanollm.posttrain.runner import optimize
from nanollm.revision import episode, lesson, study
from nanollm.revision import questions as q


class Motion:
    def __init__(self, mesh):
        self.mesh = mesh
        self.calls = []
        self.poison = False

    def stress(self, points, load, pitch):
        self.calls.append(np.asarray(points).tolist())
        x, y, k = np.asarray(points).T[:, :, None]
        z = np.zeros((len(x), 36))
        u = 0.20 + 0.01 * x + 0.001 * y + 0.0001 * k + 0.01 * q.kinetic.OFFSETS[0] + z
        if self.poison:
            u[x[:, 0] > 1] = 0.0
        return dict(
            state=z.astype("i"),
            energy_error_fraction=z,
            delivery_fraction=u,
            ratio_fraction=z + 1,
            peak_phase_teeth=z + 0.03,
            phase_std_teeth=z,
            peak_reaction_nn=z + 1,
            min_r_over_sigma=z + 0.9,
            completion=z + 1,
        )


@pytest.fixture
def tables(monkeypatch):
    records = {}

    def recorded(mesh):
        return records.setdefault(mesh, Motion(mesh))

    monkeypatch.setattr(episode, "recorded", recorded)
    monkeypatch.setattr(moving_arena, "recorded", recorded)
    return recorded


def parent(split="train", support=8):
    mesh = q.bank.GEARS[split][0]
    b = q.MovingBrief(mesh, 1, 2, 1, 1, 360, 18, support, "delivery")
    return Example(
        split,
        "mesh/" + mesh,
        "drive",
        "moore",
        mesh,
        (),
        f"Install at {support} on {mesh}",
        GEAR_ACTIONS,
        "442",
        details(b),
    )


def test_feedback_only_prices_attempts(tables):
    row = parent()
    tracker = tables(row.object)
    s = episode.State(row, ("000", "002"), True)
    text = s.text()
    assert tracker.calls == [[[1, 1, 0], [1, 1, 2]]]
    tracker.poison = True
    assert s.text() == text and "442" not in text
    before = list(tracker.calls)
    blind = replace(s, visible=False)
    assert blind.text().splitlines()[-2] == "Scores hidden. Already tried 000 002"
    assert before == tracker.calls
    assert "000" not in s.legal and len(s.legal) == 73
    for codes in (("111", "111"), ("AAA",), (), GEAR_ACTIONS[:5]):
        with pytest.raises(ValueError, match="history"):
            replace(s, codes=codes)
    readings = s.observe()
    assert readings[0]["spacing"] == pytest.approx(0.014)
    assert readings[0]["passed"] == 36
    assert readings[0]["axial"] == pytest.approx(0)


def test_price_and_incumbent_ties(tables):
    row = parent()
    state = episode.State(row, ("442",), True)
    game = state.game()
    assert len(set(game.robust)) == 1 and game.robust.min() > game.utility.max()
    assert state.example().answer == "441"
    record = episode.trace(row, ["000", "442", "111"])
    episode.history_score(state.brief.payoffs(), record)
    assert record["best"] == "442" and record["passing"]
    record["attempts"][0]["passed"] = 0
    with pytest.raises(ValueError, match="stress"):
        episode.history_score(state.brief.payoffs(), record)
    with pytest.raises(ValueError, match="repeated"):
        episode.trace(row, ["000", "000"])


def test_additional_grids_separate_physics_from_preferences():
    cfg = q.settings()
    old = [q.MovingBrief("S8-H16", 3, 2, 1, 2, 360, 18, 4, "delivery")]
    briefs = list(q.additional(old, cfg))
    keys = {(q.cell(b), q.grid(b)) for b in briefs}
    assert len(briefs) == len(keys) == 576
    assert (q.cell(old[0]), q.grid(old[0])) not in keys
    assert briefs == list(q.additional(old, cfg))
    preferences = {(q.cell(b), b.support, b.goal) for b in briefs}
    assert len(preferences) == 576
    assert len(q.available()) == 330


def test_sft_league_separation_and_replay(tables, tmp_path):
    cfg = q.settings()
    row = parent("validation")
    counts = Counter()
    records = list(q.supervised([row], {row.id: row.actions[:5]}, cfg, counts))
    assert len(records) == 4 and counts == {("parent", True): 1}
    assert records[-1].answer == "442"
    file = tmp_path / "sample.parquet"
    assert q.store_rows(file, records) == q.store_rows(file, records)
    with pytest.raises(ValueError, match="Different"):
        q.store_rows(file, records[:1])
    with pytest.raises(ValueError, match="Missing"):
        lesson.games(records[:3], [row])
    with pytest.raises(ValueError, match="changed"):
        lesson.games([replace(records[0], answer="441"), *records[1:]], [row])
    with pytest.raises(ValueError, match="branched"):
        lesson.games([episode.State(row, ("222",), True).example(), *records[1:]], [row])
    logits = torch.zeros((len(records), len(ACTIONS)))
    logits[:, ACTION_ID["000"]] = 100
    logits[:, ACTION_ID["442"]] = 70
    score, picks = lesson.Score(records, [row]).summarize(logits, torch.zeros(4), True)
    assert score["components"]["improved"] == 1 and score["components"]["legal_mass"] < 1e-8
    assert {p["actions"][0] for p in picks} == {"442"}
    chosen = study.draw(records, logits, cfg)
    assert chosen == list(reversed(study.draw(records[::-1], logits.flip(0), cfg)))
    assert all(r["code"] == "442" for r in chosen)


def test_revision_engine_both_phases(tables, tmp_path):
    pytest.importorskip("transformers")
    from test_decoder import tiny

    model = tiny("gpt-oss")
    model.projection = torch.nn.Linear(48, len(ACTIONS) + 2, bias=False).requires_grad_(False)

    class Codec:
        pad = 0

        @staticmethod
        def prompt(text):
            return [x % 111 + 1 for x in (text[:5] + text[-19:]).encode()]

    def make(name, ex):
        seq = tuple(ex.actions[:4])
        rows = [episode.State(ex, seq[:k], True).example() for k in q.STEPS]
        path = tmp_path / (name + ".parquet")
        q.store_rows(path, rows)
        prepare(model, 2, 64, path, tmp_path, reserve=0, codec=Codec())
        ds = Dataset.read(tmp_path, model.name, 2, 64, path, ex.split)
        return lesson.RevisionMix([ds], "cpu")

    validex = parent("validation")
    playex = parent("train", 12)
    train = make("train", parent())
    valid = make("validation", validex)
    play = make("play", playex)
    score = lesson.Score(valid.rows, [validex])
    decoder = Decoder(model, LoRAConfig(2, 4, 8), SparseLoRA(48, 8, 0), torch.arange(len(ACTIONS)))
    cfg = q.settings()
    for phase in ("sft", "rl"):
        cfg[phase].update(epochs=1, batch=4)
        opponent = Referee(play, lesson.games(play.rows, [playex])) if phase == "rl" else None
        engine = Engine(
            decoder, cfg, phase, train, play if phase == "rl" else None, referee=opponent
        )
        folder = tmp_path / phase
        key = progress.initialize(folder, cfg)
        result = optimize(engine, valid, score, folder, key)
        assert result["duels"] == (64 if phase == "rl" else 0)
        assert result["epochs"] == 1


def test_closed_loop_visibility_and_identity(tables, tmp_path, monkeypatch):
    from nanollm.revision import assess

    test = tmp_path / "test"
    monkeypatch.setattr(assess, "TEST", test)
    monkeypatch.setattr(assess, "QUESTIONS", tmp_path)
    monkeypatch.setattr(assess, "EDITOR", tmp_path)
    monkeypatch.setattr(study, "LOCK", tmp_path / "locked.json")
    q.store_json(study.LOCK, {"choice": 1})
    q.store_json(tmp_path / "test.json", {"count": 2})
    cfg = q.settings()
    cfg["test"]["bootstrap_draws"] = 20
    rows = [parent("test", k) for k in (10, 12)]

    def fake_editor(rows, opening):
        return {k: [list(row.actions[:5]) for row in rows] for k in ("editor", "revised")}

    monkeypatch.setattr(assess, "editor_actions", fake_editor)
    choice = dict(
        recommended="self_play",
        alternatives=dict(supervised="first", self_play="second"),
        revision="local",
        source="before",
    )
    calls = []

    def predictions(batch):
        calls.append([r.prompt for r in batch])
        scores = torch.zeros(len(batch), len(ACTIONS))
        for i, r in enumerate(batch):
            # The blind rollout always chooses the first unused action.
            if episode.INTRO in r.prompt and "hidden" not in r.prompt:
                scores[i, ACTION_ID[r.actions[-1]]] = 30
        return lesson.ranks(batch, scores, torch.zeros(len(batch)))

    report, scored = assess.rollout(cfg, choice, rows, predictions)
    assert len(calls) == 13
    assert "442" not in calls[1][0] and "442" in calls[2][0]
    assert "Scores hidden" in calls[9][0]
    assert scored[0]["results"]["self_play"]["move"] == "442"
    assert scored[0]["results"]["blind"]["move"] == "011"
    assert report["summary"]["contrasts"]["recommended_vs_blind"]["changed_final"] == 2
    assert assess.rollout(cfg, choice, rows) == (report, scored)
    with pytest.raises(ValueError, match="checkpoint"):
        assess.rollout(cfg, dict(choice, source="elsewhere"), rows)
    with pytest.raises(ValueError, match="prompt"):
        assess.rollout(cfg, choice, rows[::-1])


def test_recorded_drive_calls_replay_on_cpu(tables, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from nanollm.replay import record
    from nanollm.revision import design
    from nanollm.search.env import Request

    ex = parent()
    spec = json.loads(ex.details)
    folder = tmp_path / "observations"
    file = tmp_path / "spec.json"
    q.store_json(file, spec)
    meta = tmp_path / "designer.json"
    q.store_json(
        meta,
        dict(
            model="testing",
            revision="0",
            choice=dict(recommended="sft"),
            files={"adapter_model.safetensors": "hash"},
        ),
    )
    model = SimpleNamespace(
        codec=SimpleNamespace(single=int), logits=lambda text: torch.arange(500).float() / 100
    )

    def propose(history, text, legal):
        query = design.request(spec, history, True)
        result = record(
            model, "drive", query, text, [legal], meta, folder / f"call-{len(history) + 1}.json"
        )
        return result.predict(text, legal)

    state, _ = design.solve(ex, propose)
    assert [a for a, _ in state.history] == ["442", "441", "440", "432", "431"]
    monkeypatch.setattr(design, "as_example", lambda *args: ex)
    monkeypatch.setattr(Request, "physical", lambda self, a: {"action": a})
    args = SimpleNamespace(
        output=tmp_path / "design",
        recorded=folder,
        adapter=None,
        spec=file,
        parent=None,
        opening=None,
        record_to=None,
        budget=5,
        no_xyz=True,
        blind=False,
    )
    design.run(args)
    assert q.read(args.output / "feedback.json")["best"] == "442"
    controllers = q.read(args.output / "design.json")["controllers"]
    assert list(controllers) == [
        "version",
        "visible",
        "opening",
        "revision",
        "parent",
        "recordings",
    ]
    assert controllers["revision"] == controllers["parent"] == q.digest(meta)
    with pytest.raises(ValueError, match="request"):
        design.run(SimpleNamespace(**{**vars(args), "output": tmp_path / "wrong", "blind": True}))


def test_packaged_decisions_and_history(tables, tmp_path):
    import pyarrow as pa

    from atompile import revisions
    from nanollm.revision import outcomes

    cfg = q.settings()
    cfg["test"]["bootstrap_draws"] = 50
    rows = [parent("test", 8), parent("test", 12)]
    keys = cfg["test"]["policies"]
    proposed = {
        k: [
            list(r.actions[:1] if k == "opening" else r.actions if k == "screen" else r.actions[:5])
            for r in rows
        ]
        for k in keys
    }
    scored = outcomes.summarize(cfg, rows, proposed, "self_play")[1]
    table = pa.Table.from_pylist(list(revisions.comparisons(scored, keys)), schema=revisions.POLICY)
    assert table.num_rows == len(keys) * len(rows)
    table_rows = table.to_pylist()
    assert any(r["calls"] == 75 and r["move"] == "442" for r in table_rows)
    history = list(revisions.histories(rows, scored, "self_play"))
    path = tmp_path / "recommended.parquet"
    q.store_rows(path, history)
    revisions.verify_split([path], rows, "test", replay=True)
    with pytest.raises(ValueError, match="Duplicate"):
        revisions.verify_split([path], rows + rows, "test")
    with pytest.raises(ValueError, match="Changed"):
        revisions.verify_split([path, path], rows, "test")
    invalid = tmp_path / "incomplete.parquet"
    q.store_rows(invalid, history[1:])
    with pytest.raises(ValueError, match="Branched"):
        revisions.verify_split([invalid], rows, "test", replay=True)
    proposed["revised"][0] = list(rows[0].actions[1:6])
    with pytest.raises(ValueError, match="opening"):
        outcomes.summarize(cfg, rows, proposed, "self_play")
