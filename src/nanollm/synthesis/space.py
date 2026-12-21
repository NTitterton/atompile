"""Physical meaning of the five categorical decisions in a joint design."""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from atompile.tasks import seed
from nanollm.gears import beam, carve, kinetic, parts, tandem
from nanollm.gears.surface import LOW

SPACING = tuple(i * 0.25 for i in range(-4, 5))
AXIAL = tuple(range(-3, 4))
CENTER = (0, 0, 4, 3, 0)
FIELDS = ("driver", "follower", "span", "axial", "clock")
KNOWN = ("S8", "S16")


def lower(mesh):
    if any(k not in KNOWN for k in mesh.split("-")) or len(mesh.split("-")) != 2:
        raise ValueError("Requires a supported spur-gear pair")
    return LOW["S8-S16" if mesh == "S16-S8" else mesh]


@dataclass(frozen=True)
class Window:
    pair: str
    span: float
    axial: float
    load: int
    pitch: int

    def __post_init__(self):
        low = lower(self.pair)
        if not (
            low + 0.5 <= self.span <= low + 4.5
            and -3 <= self.axial <= 3
            and 150 <= abs(self.load) <= 2000
            and 15 <= self.pitch <= 60
        ):
            raise ValueError("Outside the operating envelope")


@dataclass(frozen=True)
class Request:
    window: Window
    support: int
    goal: str

    def __post_init__(self):
        if self.goal not in kinetic.GOALS or not 3 <= self.support <= 16:
            raise ValueError("Unknown design goal or support limit")

    def __getattr__(self, key):
        if key not in ("load", "pitch"):
            raise AttributeError(key)
        return getattr(self.window, key)

    @classmethod
    def read(cls, record):
        return cls(Window(**record["window"]), record["support"], record["goal"])

    def record(self):
        return asdict(self)


def windows(cfg, role, pair):
    """Separate training, league and evaluation windows before observing their performance."""
    if role not in ("supervision", "play", "validation", "test"):
        raise ValueError("Unknown experiment")
    if pair not in cfg["training_pairs"] and not (role == "test" and pair in cfg["transfer_pairs"]):
        raise ValueError("Unexpected split")
    split = "train" if role in ("supervision", "play") else role
    first = cfg["supervision"]["windows_per_pair"] if role == "play" else 0
    count = (
        cfg["supervision"]["windows_per_pair"]
        if role == "supervision"
        else cfg[role]["requests_per_pair"]
    )
    rng = np.random.default_rng(seed(f"{cfg['seed']}/{pair}/{split}/order"))
    values = list(
        itertools.product(
            (round(lower(pair) + i * 0.25, 3) for i in range(4, 17)),
            range(-3, 4),
            cfg["loads"][split],
            [-1, 1],
            cfg["pitch_times"][split],
        )
    )
    if first + count > len(values):
        raise ValueError("Too few independent operating windows")
    return [
        Window(pair, d, z, p * sign, t)
        for d, z, p, sign, t in (
            values[i] for i in rng.permutation(len(values))[first : first + count]
        )
    ]


def requests(cfg, role, pair):
    if role == "supervision":
        raise ValueError("Supervised targets use all objectives")
    settings = cfg["supervision"]
    objectives = list(itertools.product(settings["support"], settings["goals"]))
    rng = np.random.default_rng(seed(f"{cfg['seed']}/{pair}/{role}/goals"))
    order = []
    requests = []
    for w in windows(cfg, role, pair):
        if not order:
            order = [int(i) for i in rng.permutation(len(objectives))]
        requests.append(Request(w, *objectives[order.pop()]))
    return requests


def program_codes(program):
    if len(program) != 5 or not all(
        isinstance(j, (int, np.integer)) and 0 <= j < 100 for j in program
    ):
        raise ValueError("Expected five integer fields")
    return [f"{i}{v:02d}" for i, v in enumerate(program)]


def stresses(cfg, req, role, index, epoch=0):
    """The competitors share nominal operation, mount errors and the harder duty."""
    if role not in ("play", "validation", "test"):
        raise ValueError(role)
    rng = np.random.default_rng(
        seed(f"{cfg['seed']}/{req.window.pair}/{role}/{index}/{epoch}/stress")
    )
    out = [{}]
    teeth = int(req.window.pair.split("-")[0][1:])
    for i in range(cfg[role]["stresses"]):
        start = int(rng.integers(0, teeth // 2)) * 2 + int(role == "test")
        trial = dict(
            span_delta=round(float(rng.uniform(-0.25, 0.25)), 6),
            axial_delta=round(float(rng.uniform(-0.9, 0.9)), 6),
            start=start,
        )
        if i == 1:
            trial.update(
                load_pn_nm=round(req.load * 1.4),
                pitch_ps=req.pitch * 0.75,
                scale=round(float(rng.uniform(0.99, 1.01)), 6),
            )
        if i == 2:
            trial.update(cold=True, load_pn_nm=-req.load)
        out.append(trial)
    return out


def robustness(outcomes):
    u = [y["utility"] for y in outcomes]
    return 0.25 * u[0] + 0.25 * sum(u) / len(u) + 0.5 * min(u)


def rerate(m, support, goal):
    """The physical trajectory is independent of the support limit and design objective."""
    if m["status"] == "unseated":
        return dict(m)
    data = {
        k: np.asarray(v if v is not None else np.nan)
        for k, v in m.items()
        if k not in ("mesh", "status")
    }
    data["state"] = np.asarray(kinetic.STATES.index(m["status"]))
    if "pitch_ps" not in m or "requested_pitches" not in m or m["cold_start"]:
        raise ValueError("Expected a warm nominal run")
    expected = math.ceil(m["pitch_ps"] * m["requested_pitches"] / m["dt_ps"])
    data["completion"] = np.asarray(m["steps"] / expected)
    u, valid, accurate = kinetic.assess(data, support, goal)
    return {**m, "utility": float(u), "accurate": bool(accurate), "admissible": bool(valid)}


class Domain:
    """Instantiate only verified cuts from the common ten-row language."""

    def __init__(self):
        self.parts = {key: carve.catalog(parts.cad(key))[0] for key in KNOWN}
        if self.parts["S8"].keys() != self.parts["S16"].keys():
            raise ValueError("The two rotors require the same cut labels")
        self.cuts = tuple(sorted(self.parts["S8"]))
        if len(self.cuts) != 44 or self.cuts[0] != 0:
            raise ValueError("Changed cut space")
        self.driver = lru_cache(maxsize=64)(self._driver)

    def _driver(self, key, cut, start):
        rotor = self.parts[key][cut].part
        return beam.reorient(rotor, start * rotor.period) if start else rotor

    def choices(self, pair):
        lower(pair)
        return (
            self.cuts,
            self.cuts,
            tuple(range(len(SPACING))),
            tuple(range(len(AXIAL))),
            tuple(range(int(pair.split("-")[1][1:]))),
        )

    def build(self, window, program, start=0):
        program_codes(program)
        if any(
            value not in allowed
            for value, allowed in zip(program, self.choices(window.pair), strict=True)
        ):
            raise ValueError("Unknown assembly command")
        a, b, x, z, k = map(int, program)
        d, f = window.pair.split("-")
        if not 0 <= start < self.parts[d][a].part.teeth:
            raise ValueError("Invalid driver pitch")
        mesh = parts.Mesh(self.driver(d, a, start), self.parts[f][b].part)
        mount = tandem.Mount(
            round(window.span + SPACING[x], 6),
            window.axial + AXIAL[z],
            (k - start) % mesh.follower.teeth,
        )
        return mesh, mount

    def measure(self, job):
        req, program, condition, pitches, dt = job
        mesh, mount = self.build(req.window, program, condition.get("start", 0))
        if pitches == "cycle":
            pitches = math.lcm(mesh.driver.teeth, mesh.follower.teeth)
        return tandem.evaluate(mesh, mount, req, condition, pitches=pitches, dt=dt)

    def competitors(self, cfg, window, idx):
        """Give the nominal teacher a fixed budget and explicit stock controls."""
        n = cfg["supervision"]["programs"]
        if not 2 <= n <= 128:
            raise ValueError("Bad nominal budget")
        rng = np.random.default_rng(seed(f"{cfg['seed']}/{window.pair}/{idx}/teacher"))
        options = self.choices(window.pair)
        chosen = [CENTER]
        while len(chosen) < n:
            a, b, x, z, k = (int(rng.choice(menu)) for menu in options)
            # Include mounts without edits and with a single modified part.
            i = len(chosen)
            program = (0 if i % 8 in (0, 1) else a, 0 if i % 8 in (0, 2) else b, x, z, k)
            if program not in chosen:
                chosen.append(program)
        return chosen
