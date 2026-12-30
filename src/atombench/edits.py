"""Grade a public transfer test against archived simulations without the ML stack."""

from __future__ import annotations

import gzip
import math
from functools import cache, cached_property

from atompile.practice import parse

from . import files, interiors, launch, transfer

NAMES = (interiors.NAME, launch.NAME)


def _archive(name):
    return files.read(f"reports/{name}.json.gz")


def _pinned(report, links):
    if any(report[k] != files.SHA256[f"reports/{name}"] for k, name in links.items()):
        raise ValueError("Study links do not match the pinned release")


def _prompt_check(t, inputs):
    if files.digest(transfer.lines(inputs)) != t.PACKET or len(inputs) != t.N:
        raise ValueError(f"Changed {t.NAME} questions")
    return inputs


def _check_values(result, reference, fields):
    for k in fields:
        a, b = result[k], reference[k]
        if (
            isinstance(a, float)
            and isinstance(b, float)
            and math.isclose(a, b, abs_tol=1e-14, rel_tol=1e-14)
        ):
            continue
        if files.encode(a) != files.encode(b):
            raise ValueError(f"Independent scorer disagrees on {k}")


class _Track:
    answers = transfer.ANSWERS

    @property
    def packet(self):
        return self.game.PACKET

    @property
    def format(self):
        return f"atombench-{self.name}-run-1"

    def normalize(self, response, q):
        return self.game.normalize(response, q)

    def questions(self, view="original"):
        if view != "original":
            raise ValueError("Submit one set of moves")
        return [q.copy() for q in self._questions]

    def question(self, key):
        for i, q in enumerate(self.questions()):
            if q["id"] == key:
                return i, q
        raise ValueError(f"Unknown ID for {self.name}. Try {self.questions()[0]['id']}.")

    def export(self):
        first = self.questions()[0]["id"]
        text = (
            f"AtomBench 1.0 • {self.name.title()}\n\n"
            f"There are {self.game.N} drawings. For each, pass only the prompt field to the player.\n"
            "Start fresh for each drawing, with one reply and no tools or feedback.\n"
            f"Collect an integer move from 0 to {self.game.WIDTH - 1}. Save one line per ID in answers.jsonl.\n"
            f'For example {{"id":"{first}","move":0}}\n\n'
            f"{self.penalty}\n\n"
            "These questions are public. Report any prior exposure and the exact model revision.\n"
            "Do not give the entrant access to grading assets during a run.\n\n"
            "New data © 2026 Nick Titterton. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/\n"
            "Based on Tom Moore's Diamond Machine Parts. The original notice is included.\n"
        )
        return {
            "questions.jsonl": transfer.lines(self.questions()),
            "README.txt": text.encode(),
            "Diamond_Machine_Parts.LICENSE": files.read(files.CREDIT),
        }

    def score(self, raw):
        moves, issues = transfer.decode(raw, self.questions(), self.game.WIDTH)
        outcomes = self.evaluate(moves)
        return dict(track=self.name, packet=self.packet, issues=issues, **outcomes)

    def replay(self, player, *, shared=False):
        votes = self.votes(shared)
        if player not in votes:
            raise ValueError(f"Unknown player. See 'atombench {self.name} list'.")
        raw = transfer.submit(self.questions(), votes[player], self.game.WIDTH)
        scores = self.score(raw)
        self.compare(player, scores, shared)
        return scores, raw

    def board(self, shared=False):
        return {k: self.compact(self.replay(k, shared=shared)[0]) for k in self.votes(shared)}

    def verify(self):
        players = self.votes()
        self.board()
        contexts = 1
        if self.name == interiors.NAME:
            self.board(True)
            contexts += 1
        return dict(
            questions=len(self.questions()),
            choices=self.game.WIDTH,
            options=self.game.N * self.game.WIDTH,
            contexts=contexts,
            recorded_players=len(players) - 1,
            recorded_decisions=(len(players) - 1) * self.game.N * contexts,
            questions_sha256=self.packet,
            hindsight="best",
        )


class _Interiors(_Track):
    game = interiors
    name = game.NAME
    penalty = "A missing, duplicated or invalid move scores -1 on both grids."
    objective = (
        "Mean bounded reward on the weakest sector. Use the same moves after shifting loads."
    )

    @cached_property
    def _questions(self):
        return _prompt_check(
            self.game, interiors.prepare(files.report("new-wheels"), _archive("new-wheels"))
        )

    @cached_property
    def _answers(self):
        result = files.report("bounded-chains")
        _pinned(
            result,
            dict(
                plan="new-wheels.json",
                picks="bounded-choices.json",
                detail="bounded-chains.json.gz",
            ),
        )
        detail = parse(gzip.decompress(_archive("bounded-chains")))
        picks = files.report("bounded-choices")
        if detail["ids"] != picks["ids"] or picks["ids"] != [q["id"] for q in self._questions]:
            raise ValueError("Gear sequence changed")
        matrix = {s: detail[s]["weakest_ppm"] for s in interiors.GRIDS}
        # Both logit extraction paths rank exactly the same list of edits.
        tables = {}
        for way in ("unshared", "shared"):
            records = {
                **picks["answers"][way]["designers"],
                "estimate": picks["estimate"],
                "first": [0] * interiors.N,
            }
            for grid, rows in matrix.items():
                opt = [v.index(max(v)) for v in rows]
                if detail[grid]["decisions"][way]["positions"] != dict(records, best=opt):
                    raise ValueError("Changed decisions between ballots and grades")
                if grid == "original":
                    tables[way] = dict(records, best=opt)
        return result, matrix, tables

    def votes(self, shared=False):
        return self._answers[2]["shared" if shared else "unshared"]

    def evaluate(self, moves):
        return dict(grids=interiors.evaluate(self._questions, self._answers[1], moves))

    def compare(self, player, scores, shared):
        result = self._answers[0]
        way = "shared" if shared else "unshared"
        for grid, groups in scores["grids"].items():
            # The study computes a separate upper bound on each grid. Here
            # even the hindsight entrant must keep its primary-grid choice.
            if player == "best" and grid == "shifted":
                continue
            for family, value in groups.items():
                expected = result["results"][grid][way][family]["players"][player]
                _check_values(
                    value,
                    expected,
                    ("wheels", "positive", "passes", "pass_rate", "unresolved", "reward"),
                )
                if value["valid"] != expected["selections"]:
                    raise ValueError("Choice count changed")

    def compact(self, result):
        a, b = [result["grids"][s]["all"] for s in interiors.GRIDS]
        return dict(
            reward=a["reward"],
            passes=a["passes"],
            shifted_reward=b["reward"],
            shifted_passes=b["passes"],
        )

    def explain(self, key):
        i, question = self.question(key)
        rows = self._answers[1]
        values = [
            {"move": j, **{k: rows[k][i][j] for k in interiors.GRIDS}}
            for j in range(interiors.WIDTH)
        ]
        return dict(
            **question,
            unit="weakest gain in ppm",
            unresolved=interiors.FAILED,
            options=values,
            best=self.votes()["best"][i],
        )


class _Launch(_Track):
    game = launch
    name = game.NAME
    penalty = "Missing, duplicated and invalid choices receive zero gain. The draft stays in the denominator."
    objective = "Mean increase in passing starts after reverting proposals without a net gain."

    @cached_property
    def _starts(self):
        data = files.report("launch-training")
        _pinned(data, dict(plan="launch-repair-plan.json", archive="launch-training.json.gz"))
        return launch.inventory(
            files.report("launch-repair-plan"), data, _archive("launch-training")
        )

    @cached_property
    def _questions(self):
        return _prompt_check(self.game, launch.prepare(self._starts))

    @cached_property
    def _answers(self):
        result = files.report("launch-repair")
        _pinned(
            result,
            dict(
                plan="launch-repair-plan.json",
                inputs="launch-training.json",
                choices="launch-picks.json",
                answers="launch-transfer.json",
                details="launch-repair.json.gz",
            ),
        )
        report = files.report("launch-transfer")
        _pinned(report, dict(proposals="launch-picks.json", archive="launch-transfer.json.gz"))
        matrix = launch.measurements(self._starts, report, _archive("launch-transfer"))
        detail = parse(gzip.decompress(_archive("launch-repair")))
        choices = files.report("launch-picks")["picks"]
        votes = {name: seq[: launch.N] for name, seq in choices["moves"].items()}
        votes["best"] = []
        if len(detail) != launch.N + 16 or set(votes) != set(result["test"]["methods"]):
            raise ValueError("Unexpected launch comparison")
        for i, (_, word, mask) in enumerate(self._starts):
            if detail[i]["draft"] != word:
                raise ValueError("Draft changed")
            moves = launch.edits(word)
            votes["best"].append(launch.best(mask, matrix[i]))
            for k, v in votes.items():
                index = v[i]
                if k != "best" and choices["edited"][k][i] != moves[index]:
                    raise ValueError("Submitted tooth changed")
                counts = launch.breakdown(mask, matrix[i][index][0])
                if detail[i]["methods"][k] != dict(**counts, action=index, word=moves[index]):
                    raise ValueError("Individual repair differs from study")
        return result, matrix, votes

    def votes(self, shared=False):
        if shared:
            raise ValueError("Launch uses one presentation")
        return self._answers[2]

    def evaluate(self, moves):
        return dict(test=launch.evaluate(self._starts, self._answers[1], moves))

    def compare(self, player, scores, shared):
        expected = self._answers[0]["test"]
        _check_values(scores["test"], expected, ("requests", "improvable", "initial"))
        methods = expected["methods"][player]
        _check_values(scores["test"], methods, methods)

    def compact(self, result):
        t = result["test"]
        return dict(
            gain=t["mean"],
            before_fallback=t["mean_raw"],
            better=t["better"],
            worse=t["worse"],
            lost_starts=t["accepted_losses"],
        )

    def explain(self, key):
        i, q = self.question(key)
        _, word, mask = self._starts[i]
        options = self._answers[1][i]
        rows = [
            dict(move=j, word=v, **launch.breakdown(mask, options[j][0]))
            for j, v in enumerate(launch.edits(word))
        ]
        return dict(
            **q,
            initial=mask.bit_count(),
            conditions=launch.CONDITIONS,
            options=rows,
            best=self.votes()["best"][i],
        )


@cache
def track(name):
    if name == interiors.NAME:
        return _Interiors()
    if name == launch.NAME:
        return _Launch()
    raise ValueError(f"Unknown transfer test {name}")
