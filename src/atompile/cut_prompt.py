"""Two Cuts drawings and instructions shared by the open questions and AtomPile."""

SIZES = {"train": 1920, "test": 480, "repeat": 120}


def holes(w):
    if (
        type(w) is not str
        or len(w) != 16
        or w.count("X") != 1
        or w.count("Y") != 1
        or set(w) - set("0123XY")
        or w.index("X") >= w.index("Y")
    ):
        raise ValueError("Invalid drawing")
    return w.index("X"), w.index("Y")


def ident(split, i):
    if split not in SIZES or type(i) is not int or not 0 <= i < SIZES[split]:
        raise ValueError("Unknown drawing")
    return f"cuts-{split}-{i:04d}"


def instructions(w, inspector=False):
    if type(inspector) is not bool:
        raise ValueError("Choose either role")
    x, y = holes(w)
    task = (
        "Which opening gains the most from switching the designer's pair to the best pair for that opening? "
        "Compare the eight-start means there. Return one integer 0 through 15. The designer chooses independently."
        if inspector
        else "Choose X then Y to maximize the mean score over all 128 starts. "
        "Return exactly two digits without spaces. The first digit may be 0."
    )
    return (
        f"Carbon gear pair, 115570.736 Da. The 16 driven teeth in order are {w}. "
        f"Site numbers start at 0. Sites X at {x} and Y at {y} allow cuts 0, 1, 2 or 3. "
        "There are eight starts per opening. A start earns zero if it fails at any nominal brake "
        "setting of 650, 787.5, 925, 1062.5 and 1200 pN nm. Otherwise credit is the ratio of summed "
        "uniform-speed work to summed input energy over those settings, capped at one. " + task
    )
