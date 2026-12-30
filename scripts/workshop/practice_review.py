"""Rebuild an offline question-by-question review from the published practice scores."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from atompile import inkling_practice as ink
from atompile import practice as s
from atompile import practice_compare as c
from atompile import practice_scores as a

TEMPLATE = Path(__file__).with_suffix(".html")
FORM = TEMPLATE.with_name("practice_form.html")
PAGE = a.HOME / "review.html"
PRIMARY = {
    "output": "exact_best",
    "light": "exact_best",
    "diameter": "exact_best",
    "forecast": "correct",
    "mount": "all_eight",
    "repair": "change",
    "exchange": "score",
}


def observation(q, i):
    """Describe measurements in the units of the original question."""
    e = q["event"]
    t = q["choices"][i]
    if e == "forecast":
        return "Observed" if i == q["truth"] else "—"
    if e in s.OPTIMIZE:
        if t["none"]:
            return "No eligible design" if i in s.best(q) else "Eligible design available"
        parts = ["Qualifies" if t["qualified"] else "Ineligible"]
        if not t.get("within_budget", True):
            parts.append("over mass limit")
        if e == "output":
            parts.append(f"{t['passing']}/{t['starts']} starts")
            if (torque := t["floor_pN_nm"]) is not None:
                parts.append(f"{torque:,.3f} pN nm floor")
        if e == "diameter":
            parts.extend([f"{t['diameter_A']:.5f} Å", "cycle " + t["cycle"]])
        parts.append(f"{t['mass_mDa'] / 1000:,.3f} Da")
        return " · ".join(parts)
    parts = [f"{sum(t['passed'])}/8", "".join(map(str, t["passed"]))]
    if e == "repair":
        parts.append("replaced" if t["installed"] else "draft kept")
        parts.append(f"change {s.game(q, i)['gain']:+.4f}")
    if e == "exchange":
        parts.append(f"score {s.game(q, i)['game']:.4f}")
    return " · ".join(parts)


def split(row):
    parts = row["prompt"].splitlines()
    start = next(i for i, x in enumerate(parts) if x.startswith("A "))
    opts = parts[start : start + 6]
    if [x[:2] for x in opts] != [k + " " for k in s.LETTERS]:
        raise ValueError("Expected six option lines")
    return dict(
        head="\n".join(parts[:start]),
        options=[x[2:] for x in opts],
        tail="\n".join(parts[start + 6 :]),
    )


def question(q, prompts):
    event, name = q["event"], q["id"]
    text = split(prompts["original", name])
    if event != "forecast":
        rotated = dict(text, options=text["options"][3:] + text["options"][:3])
        if split(prompts["rotated", name]) != rotated:
            raise ValueError("Reordering changed the text of a physical decision")
    actions = [t["action"] for t in q["choices"]]
    field = c.PRIMARY[event]
    return dict(
        id=name,
        event=event,
        **text,
        observed=[observation(q, i) for i in range(6)],
        action=[actions.index(t) for t in actions],
        best=s.best(q),
        values=[s.one(q, (i, 0))[field] for i in range(6)],
        missing=s.one(q, None)[field],
    )


def player(items, groups, report):
    """Use physical indices in the review. Check every total against the official score."""
    data = {}
    scores = {}
    for view in s.ORDERS:
        summary = s.score(items, groups[view], view=view)
        submitted = []
        for q in items:
            if view == "rotated" and q["event"] == "forecast":
                continue
            i, p = groups[view][q["id"]]
            submitted.append(i if q["event"] != "forecast" else [i, p])
        data[view] = submitted
        for event, record in summary.items():
            official = report[view][event]
            if any(official[key] != value for key, value in record.items()):
                raise ValueError("Different event score")
        scores[view] = {k: v[PRIMARY[k]] for k, v in summary.items()}
    if s.stability(items, **groups) != report["consistency"]:
        raise ValueError("Different repeated decisions")
    return dict(**data, scores=scores)


def render(items, players, evidence):
    records = a.questions()
    prompts = {(row["view"], row["id"]): row for row in records}
    if [row["id"] for row in records] != [
        q["id"]
        for view in s.ORDERS
        for q in items
        if view == "original" or q["event"] != "forecast"
    ]:
        raise ValueError("Key and prompt orders differ")
    data = dict(
        version=s.RECEIPT,
        original=[question(q, prompts) for q in items],
        rotated=[dict(id=q["id"], event=q["event"]) for q in items if q["event"] != "forecast"],
        players=players,
        evidence=evidence,
    )
    template = TEMPLATE.read_bytes()
    source = FORM.read_bytes()
    session = source.split(b'<script id="session">')[1].split(b"</script>", 1)[0]
    if template.count(b"__SESSION__") != 1 or template.count(b"__REVIEW__") != 1:
        raise ValueError("Unexpected review template")
    return template.replace(b"__SESSION__", session).replace(
        b"__REVIEW__", a.encode(data).replace(b"<", b"\\u003c")
    )


def build():
    pins = {path.name: a.sha(path.read_bytes()) for path in (c.ANSWERS, c.RESULT, ink.RESULT)}
    report = s.parse(c.RESULT.read_bytes())
    replay = s.parse(ink.RESULT.read_bytes())
    sources = report["record"], report["replay"], pins[c.ANSWERS.name]
    if c.reproduce(*sources)[0] != report:
        raise ValueError("Cannot reproduce GPT-OSS grades")
    if ink.grade(replay["record"], replay["replay"], sources[2], *sources[:2])[0] != replay:
        raise ValueError("Cannot reproduce Inkling grades")
    items = s.load(c.KEY, s.parse(c.ANSWERS.read_bytes())["key_sha256"])
    rows = a.questions()
    _, scores = a.load(sources[0])
    players = {}
    for name in a.POLICIES:
        _, groups, _ = c.evaluate(items, rows, scores, name)
        players[name] = player(items, groups, report["scores"][name])
    group, _ = ink.results(items, ink.read(ink.RECORD, replay["record"]))
    players["inkling"] = player(items, group, replay["inkling"])
    players["rule"] = player(items, c.rule(items), report["controls"]["rule"])
    return render(items, players, pins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="Create a new file at this path")
    args = parser.parse_args()
    raw = build()
    if args.write:
        with args.write.open("xb") as stream:
            stream.write(raw)
    elif PAGE.read_bytes() != raw:
        parser.error("The published review differs from the submitted decisions or outcomes")
    print(a.sha(raw), len(raw))


if __name__ == "__main__":
    main()
