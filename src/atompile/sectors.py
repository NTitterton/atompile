"""The public observation and rewards in Sectors. No simulator or weights needed."""

from __future__ import annotations

from math import isfinite

import numpy as np

LETTERS = "ABCDEF"
SECTORS = "01234567"
MODES = ("ordered", "relabelled")
TARGET = 2000
FIELDS = (
    "length",
    "remove_deg",
    "remove_radius",
    "remove_z",
    "fill_deg",
    "fill_radius",
    "fill_z",
    "loss",
    "gain",
    "net",
)


def observe(menu):
    """Strip proposal history, indices and labels from a public menu."""
    data = dict(
        mass_Da=round(menu["pair_mDa"] / 1000),
        score_milli=round(menu["spring_A2"] * 1000),
        options=[list(m["features"]) for m in menu["options"]],
    )
    validate(data)
    return data


def integer(x, lo, hi):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError("Invalid design feature")
    return x


def validate(data):
    if not isinstance(data, dict) or set(data) != {"mass_Da", "score_milli", "options"}:
        raise ValueError("Unexpected input fields")
    integer(data["mass_Da"], 1, 136336)
    integer(data["score_milli"], 1, 500000)
    if not isinstance(data["options"], list) or len(data["options"]) != 6:
        raise ValueError("Expected six legal edits")
    for x in data["options"]:
        if not isinstance(x, list) or len(x) != len(FIELDS):
            raise ValueError("Wrong edit dimensions")
        integer(x[0], 2, 10)
        for j in (1, 4):
            integer(x[j], 0, 359)
            integer(x[j + 1], 0, 300)
            integer(x[j + 2], -300, 300)
        for v in x[7:9]:
            integer(v, 0, 9999999)
        if integer(x[9], -9999999, 9999999) != x[8] - x[7]:
            raise ValueError("Net estimate is gain minus loss")


def permutation(mode):
    if mode not in MODES:
        raise ValueError("Unknown ordering")
    return [0, 1, 2, 3, 4, 5] if mode == "ordered" else [3, 4, 5, 0, 1, 2]


def prompt(data, mode="ordered"):
    """All distances here are in tenths of an angstrom. Scores are estimates."""
    validate(data)
    lines = [
        "Equal-mass carbon gear. Designer picks an edit A-F. Tester picks a rim sector 0-7.",
        "Pass if local stiffness rises 2000 ppm. Earn half for passing all sectors and half for passing the selected sector. Tester wants failure.",
        "Sectors start at 0 degrees and run counterclockwise in 45 degree steps.",
        f"Pair {data['mass_Da']} Da. Whole-rim spring score x1000: {data['score_milli']}.",
        "Edit: chain length, cut then fill (degrees, radius and z in 0.1 A), estimated whole-rim loss, gain, net in ppm.",
    ]
    for letter, i in zip(LETTERS, permutation(mode), strict=True):
        lines.append(letter + " " + " ".join(map(str, data["options"][i])))
    return "\n".join([*lines, "Answer with one code for your role."])


def stiffness(value):
    a = np.asarray(value)
    if (
        a.shape != (7, 16)
        or a.dtype.kind not in "fiu"
        or not np.isfinite(a).all()
        or np.min(a) <= 0
    ):
        raise ValueError("Expected positive stiffnesses for seven designs and 16 loads")
    return a.astype(float)


def changes(value, shifted=False):
    """Six by eight relative changes in parts per million."""
    if type(shifted) is not bool:
        raise ValueError("Invalid direction")
    data = stiffness(value)[:, 8 * int(shifted) : 8 * int(shifted) + 8]
    with np.errstate(over="ignore"):
        ppm = (data[1:] / data[0] - 1.0) * 1e6
    if not np.isfinite(ppm).all():
        raise ValueError("Nonfinite change")
    return ppm


def outcomes(value, shifted=False, threshold=TARGET):
    if type(threshold) is not int or threshold not in (500, 2000, 5000):
        raise ValueError("Unknown stiffness target")
    ppm = changes(value, shifted)
    if np.any(abs(ppm - threshold) < 0.0001):
        raise ValueError("Unresolved comparison near cutoff")
    return (ppm >= threshold).astype(np.uint8)


def matrix(bits):
    y = np.asarray(bits)
    if y.shape != (6, 8) or y.dtype.kind not in "iub" or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected six sets of eight pass bits")
    b = y.astype(float)
    return (b + b.min(1, keepdims=True)) * 0.5


def score(bits):
    return matrix(bits).mean(1)


def features(data):
    """The numerical control uses only information available in the prompt."""
    validate(data)
    a = np.asarray(data["options"], float)
    n, b, r, h, d, s, z, loss, gain, net = a.T
    theta, phi = np.radians(b), np.radians(d)
    with np.errstate(invalid="raise"):
        return np.column_stack(
            [
                n,
                np.cos(theta),
                np.sin(theta),
                r,
                h,
                np.abs(h),
                np.cos(phi),
                np.sin(phi),
                s,
                z,
                np.abs(z),
                np.cos(phi - theta),
                abs(s - r),
                abs(h - z),
                loss,
                gain,
                net,
                np.log1p(loss),
                np.log1p(gain),
                np.sign(net) * np.log1p(abs(net)),
                net > 0,
                gain > loss * 2,
                (gain - loss) / (gain + loss + 1),
                n * net,
                net * data["score_milli"] / 1e3,
                net * data["mass_Da"] / 1e3,
            ]
        )


class Rules:
    """Ridge on the centered scores of the six options. Ties go to first."""

    def __init__(self, obs, bits):
        if len(obs) != len(bits) or not len(obs):
            raise ValueError("Need a label matrix for each training observation")
        x = np.stack([features(o) for o in obs])
        y = np.stack([score(b) for b in bits])
        x = (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
        y = (y - y.mean(1, keepdims=True)).ravel()
        scale = x.std(axis=0)
        scale[scale < 1e-9] = 1
        u = x / scale
        self.weights = np.linalg.solve(u.T @ u + np.eye(u.shape[1]), u.T @ y) / scale
        if not all(map(isfinite, self.weights)):
            raise ValueError("Nonfinite rule")

    def predict(self, data):
        x = features(data)
        a = np.asarray(data["options"])
        estimates = np.round((x - x.mean(0)) @ self.weights, 10)
        return dict(
            first=0,
            loss=int(a[:, 7].argmin()),
            gain=int(a[:, 8].argmax()),
            net=int(a[:, 9].argmax()),
            ridge=int(estimates.argmax()),
        )

    def controls(self, observations):
        rows = [self.predict(r) for r in observations]
        if not rows:
            raise ValueError("Missing evaluation menus")
        return {k: [row[k] for row in rows] for k in rows[0]}
