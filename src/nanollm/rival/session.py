"""Two successive six-number repairs and all three measured candidates.

The same record works for a human, a language model and a geometric policy.
This module does not need a tokenizer, Torch or a checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from atompile import resources
from atompile.fetch import digest

from . import game, program

FORMAT = "nanollm-repair-session-v1"
MODE = {"dt": 0.02, "pitches": 16}
TEST = {"dt": 0.005, "pitches": 16}
LIMIT = 2


def configure():
    """Locate the same frozen tolerances in a package, checkout or temporary build."""
    src = resources.SNAPSHOTS.parents[1] / "configs/rivals.json"
    if digest(src) != game.PIN:
        raise ValueError("Changed repair simulator protocol")
    if src != game.CONFIG:
        game.CONFIG = src
        game.settings.cache_clear()
    return game.settings()


@dataclass
class Session:
    installation: game.Installation
    first: game.Build
    initial: list
    _line: list = field(init=False, repr=False)
    _actions: list = field(init=False, default_factory=list, repr=False)

    def __post_init__(self):
        game.check(self.first, self.installation, MODE, self.initial)
        self._line = [(self.first, self.initial)]

    @property
    def current(self):
        return self._line[-1]

    @property
    def attempts(self):
        return len(self._actions)

    @property
    def finished(self):
        return self.attempts == LIMIT

    @property
    def choice(self):
        scores = [game.grade(g) for b, g in self._line]
        return max(range(len(scores)), key=scores.__getitem__)

    @property
    def best(self):
        return self._line[self.choice]

    def observation(self, *, readings=True):
        if self.finished:
            raise ValueError("Both attempts have been used")
        b, group = self.current
        return program.describe(b, self.installation, group if readings else None)

    def append(self, code, *, simulate=None, records=None):
        """Make the next edit on the most recent proposal, even if that proposal lost."""
        if self.finished:
            raise ValueError("Both attempts have been used")
        if (simulate is None) == (records is None):
            raise ValueError("Supply either the simulator or the recorded measurements")
        b, old = self.current
        updated = program.Edit.parse(code).apply(b)
        if records is None:
            records = old if b == updated else simulate(updated, self.installation, MODE)
        if b == updated and old != records:
            raise ValueError("An unchanged build must retain the same readings")
        group = game.check(updated, self.installation, MODE, records)
        self._actions.append(code)
        self._line.append((updated, group))

    def entries(self):
        for i, (b, group) in enumerate(self._line):
            prior, before = self._line[max(0, i - 1)]
            yield dict(
                index=i,
                edit=self._actions[i - 1] if i else None,
                changed=prior != b,
                fault_before=program.diagnosis(before) if i else None,
                **game.pack(b, self.installation, group),
            )

    def record(self):
        return dict(
            format=FORMAT,
            protocol=game.PIN,
            mode=dict(MODE),
            candidates=list(self.entries()),
            choice=self.choice,
        )

    @classmethod
    def replay(cls, data):
        rows = data["candidates"]
        if not 1 <= len(rows) <= LIMIT + 1:
            raise ValueError("Wrong number of candidates")
        build, install, group = (
            game.Build(*rows[0]["build"]),
            game.Installation(**rows[0]["stress"]),
            rows[0]["measurements"],
        )
        result = cls(install, build, group)
        for item in rows[1:]:
            result.append(item["edit"], records=item["measurements"])
        if result.record() != data:
            raise ValueError("Different stress, score, edit history or winner")
        return result


def simulate(pool):
    def run(build, installation, mode):
        return game.matches(pool, [build], [installation], mode)[0]

    return run
