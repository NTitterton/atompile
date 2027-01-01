"""Build the offline AtomBench model comparison from the public scores and choices."""

from __future__ import annotations

import argparse
from pathlib import Path

from atombench import files, launch
from atompile import direct_grades as grade
from atompile import event_results as results
from atompile.fetch import digest

TEMPLATE = Path(__file__).with_suffix(".html")
PAGE = Path("examples/benchmark/models.html")
REPORT = Path("reports/model-board.json")
MARK = b"__MODEL_RECORDS__"
LIMIT = 3_800_000
RULE = "direct-grades-1"
NOTICE = Path("third_party/Diamond_Machine_Parts.LICENSE")
CREDIT = "43ff979cc21be8d41bd92072ef0e5b81b44432f9cd932869659436d6e643c5af"


def summaries(split, card):
    """Use the same column definitions as the companion Event Results dataset."""
    event = results.questions.definition(split)
    players = results.players(split)
    if (
        set(card["players"]) != set(players)
        or card["prompts"] != event.count
        or card["field"] != event.field
    ):
        raise ValueError("Incomplete task or roster")
    rows = []
    for player in players:
        given = card["players"][player]
        stats = results.score(split, player, files.encode(given["grade"]).decode(), given["sha256"])
        rows.append([player, stats["value"], stats["answers_sha256"]])
    metric, unit, higher = results.METRICS[split]
    return dict(
        field=event.field,
        metric=metric,
        scale=unit,
        higher=higher,
        prompts=event.count,
        groups=results.questions.grouping(split, event.count - 1)[0] + 1,
        source=event.sha256,
        rows=rows,
    )


def drawing(word, identifier, before, outcomes, choices):
    """Store the pass mask once per distinct edit chosen on this question."""
    launch.edits(word)
    if len(choices) != 14 or len(outcomes) != 48 or not identifier:
        raise ValueError("Missing decisions or menu")
    if any(type(m) is not int or not 0 <= m < 48 for m in choices):
        raise ValueError("Expected one legal move per player")
    if any(type(x) is not int or not 0 <= x < 1 << 128 for x in (before, *outcomes)):
        raise ValueError("Invalid launch bit set")
    return dict(
        id=identifier,
        word=word,
        initial=f"{before:032x}",
        choices=choices,
        final={str(m): f"{outcomes[m]:032x}" for m in sorted(set(choices))},
    )


def track(split, events, event, lib, questions, card, packets):
    players = results.players(split)
    if split not in results.DESIGN or set(packets) != set(players):
        raise ValueError("Expected a complete launch design panel")
    if (
        files.digest(results.questions.transfer.lines(questions))
        != results.questions.definition(split).sha256
    ):
        raise ValueError("Unrecognised prompts")
    _, panel = grade.theme(events, event, lib, questions)
    if split == "preserve":
        inputs = [(w, s) for _, w, s in lib["observations"]()]
    else:
        inputs = [(w, s) for w, s, _ in lib["inputs"]()]
    if len(set(w for w, _ in inputs)) != len(questions):
        raise ValueError("Repeated draft")
    actions = {}
    for player in players:
        b = packets[player]
        choices, issues = results.questions.transfer.decode(b, questions, 48)
        receipt = card["players"][player]
        if (
            issues
            or files.digest(b) != receipt["sha256"]
            or grade.frequency(choices) != receipt["edits"]
        ):
            raise ValueError("Different edit sequence")
        if sum(grade.wins(panel, choices)) != grade.strict(receipt["grade"]):
            raise ValueError("Different number of wins")
        actions[player] = choices
    for reference, peers in card["paired"].items():
        if set(peers) != set(players) - {reference}:
            raise ValueError("Missing comparison")
        for player, expected in peers.items():
            if grade.paired(panel, actions[reference], actions[player]) != expected:
                raise ValueError("Changed paired result")
    rows = []
    for i, (q, (word, start), (before, after)) in enumerate(
        zip(questions, inputs, panel, strict=True)
    ):
        if before != start:
            raise ValueError("A launch was paired with the wrong observation")
        rows.append(drawing(word, q["id"], before, after, [actions[p][i] for p in players]))
    return rows


def payload(pin):
    """Regrade the submitted packets first. Never read a research work directory."""
    from nanollm.workshop import result_archive as archive

    if digest(grade.SCORE) != pin:
        raise ValueError("Choose the public Direct Events report")
    events, saved, doc = archive.entry()
    if doc["version"] != RULE or set(doc["events"]) != {
        x.event for x in results.questions.EVENTS.values()
    }:
        raise ValueError("Incomplete Direct Events report")
    panels = {}
    for split, spec in results.questions.EVENTS.items():
        card = doc["events"][spec.event]
        panel = summaries(split, card)
        if split in results.DESIGN:
            event, lib, questions, _ = events["packet"](spec.event)
            packets = grade.series(split, questions, saved)
            panel["drafts"] = track(split, events, event, lib, questions, card, packets)
        panels[split] = panel
    primary = doc["events"]["inspect-design"]["paired"][results.BASE][results.LEAGUE]
    if primary != doc["primary"]:
        raise ValueError("Different primary comparison")
    return dict(report=pin, panels=panels, primary=primary, conditions=list(launch.CONDITIONS))


def render(data):
    """Do not interpret a question, a reply or the credit text as page markup."""
    if digest(NOTICE) != CREDIT:
        raise ValueError("Different drawing notice")
    info = dict(data, notice=NOTICE.read_text())
    content = (
        files.encode(info)
        .replace(b"<", b"\\u003c")
        .replace(b">", b"\\u003e")
        .replace(b"&", b"\\u0026")
    )
    template = TEMPLATE.read_bytes()
    if template.count(MARK) != 1 or b"<" in content or len(content) > LIMIT:
        raise ValueError("Excessive or unsafe embedded data")
    html = template.replace(MARK, content)
    panels = data["panels"]
    note = dict(
        version="model-board-1",
        report=data["report"],
        template=files.digest(template),
        notice=CREDIT,
        builder=digest(Path(__file__)),
        page=files.digest(html),
        bytes=len(html),
        packed=files.digest(content),
        prompts=sum(a["prompts"] for a in panels.values()),
        scores=sum(len(a["rows"]) for a in panels.values()),
        drafts=sum(len(a.get("drafts", [])) for a in panels.values()),
        primary=data["primary"],
    )
    return html, files.encode(note)


def save(page, receipt, pair, write):
    if page == receipt or page.is_symlink() or receipt.is_symlink():
        raise ValueError("Use two separate regular files")
    if write and (page.exists() or receipt.exists()):
        raise ValueError("Use fresh paths")
    for path, content in zip((page, receipt), pair, strict=True):
        if write:
            with path.open("xb") as target:
                target.write(content)
        if path.read_bytes() != content:
            raise ValueError("Different model comparison")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", required=True, help="SHA-256 of reports/direct-events.json")
    p.add_argument("--write", action="store_true", help="create files in an empty location")
    p.add_argument("--page", type=Path, default=PAGE)
    p.add_argument("--receipt", type=Path, default=REPORT)
    a = p.parse_args()
    pair = render(payload(a.report))
    save(a.page, a.receipt, pair, a.write)
    print(files.digest(pair[0]), files.digest(pair[1]), len(pair[0]))


if __name__ == "__main__":
    main()
