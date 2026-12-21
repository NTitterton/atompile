"""Optional PettingZoo interface for paired 4:1 cold starts."""

from nanollm.bevel.duel import BearingDuel

from .cold import ColdGame


class ColdDuel(BearingDuel):
    """Designer picks one build. Tester picks one of 84 triples before seeing the design."""

    metadata = {"name": "nanollm_cold_duel_v1", "render_modes": [], "is_parallelizable": True}
    backend = ColdGame
    limit = 125.0

    @classmethod
    def open(cls, folder, *, sha256, arm, expected=False):
        return cls(cls.backend.open(folder, sha256=sha256, arm=arm), expected=expected)

    def __init__(self, game, *, expected=False):
        if game is None:
            raise ValueError("Provide the training game")
        super().__init__(game, expected=expected)
