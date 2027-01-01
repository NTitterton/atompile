"""Keep the model's one proposal distinct from the engineering search on the repeated rim."""

from __future__ import annotations

from pathlib import Path

from . import brake_choices as game
from . import brake_scores as score
from .fetch import digest

d, p = game.d, game.p
SELECT = Path("reports/brake-selection.json")
OUT = Path("reports/brake-refined.json")
TAPE = d.archive(OUT)
KEEP = 24
PANELS = d.loads.PANELS


def edits(w):
    d.s.number(w)
    return [[j, int(k)] for j, k in enumerate(w) if k != "0"]


def shortlist(rows, chosen):
    """Keep distinct completed words, including their positions relative to the axle."""
    if len(rows) != 1129 or chosen not in rows or d.REFERENCE not in rows:
        raise ValueError("Missing disclosures or gear")
    changes = {w: len(edits(w)) for w in rows}
    if sum(changes.values()) != 48 + 2 * 1080 or any(v > 2 for v in changes.values()):
        raise ValueError("Expected at most two changed teeth")
    summary = {w: r.summary() for w, r in rows.items()}
    ordered = sorted(
        (w for w in rows if changes[w] == 2),
        key=lambda w: (-summary[w]["robust"], -summary[w]["credit"], w),
    )
    if len(ordered) != 1080:
        raise ValueError("Incomplete double changes")
    promoted = ordered[:KEEP]
    roster = sorted(set(promoted) | {chosen, d.REFERENCE})
    return dict(
        pairs=len(ordered),
        order=d.stamp(ordered),
        shortlist=promoted,
        measure=roster,
        learned=chosen,
        first_excluded=ordered[KEEP],
        on_list=chosen in promoted,
        counts={str(k): sum(changes[w] == k for w in rows) for k in range(3)},
        estimates={
            w: dict(edits=edits(w), **summary[w]) for w in [*roster, ordered[KEEP]] if w in rows
        },
        rank=ordered.index(chosen) + 1 if chosen in ordered else None,
        better_count=sum(
            rows[w].robust.bit_count() > rows[d.REFERENCE].robust.bit_count() for w in ordered
        ),
    )


def selection(votes, rims):
    d.settings()
    head = d.read(p.PRED, votes, p.LIMIT)
    doc, drafts = game.verify(head["job"]["plan"], votes)
    rows = game.tasks.load_rows("repeat", doc["design"], rims, drafts["repeat"], votes)
    audit = game.nominate(drafts["repeat"], doc["probabilities"]["repeat"]["designer"]["league"])
    if audit != doc["selected"]:
        raise ValueError("Changed single-entry choice")
    return dict(
        version="brake-selection-1",
        protocol=d.PIN,
        game=p.PIN,
        ballot=votes,
        sweep=rims,
        source=digest(Path(__file__)),
        single=audit,
        **shortlist(rows, audit["word"]),
    )


def locked(pin, deep=False):
    doc = d.read(SELECT, pin)
    if (
        doc["version"] != "brake-selection-1"
        or doc["protocol"] != d.PIN
        or doc["game"] != p.PIN
        or doc["source"] != digest(Path(__file__))
        or d.REGULAR.is_symlink()
        or digest(d.REGULAR) != doc["sweep"]
        or p.PRED.is_symlink()
        or digest(p.PRED) != doc["ballot"]
        or doc["measure"] != sorted(set(doc["shortlist"]) | {d.REFERENCE, doc["learned"]})
        or len(set(doc["shortlist"])) != KEEP
        or len(doc["shortlist"]) != KEEP
        or any(len(edits(k)) != 2 for k in doc["shortlist"])
    ):
        raise ValueError("Wrong nominations")
    if deep and d.encode(doc) != d.encode(selection(doc["ballot"], doc["sweep"])):
        raise ValueError("Different coarse ranking")
    return doc


def refinement(layout, rows):
    if set(rows) != set(layout["measure"]) or any(set(r) != set(PANELS) for r in rows.values()):
        raise ValueError("Wrong set of fine estimates")
    summaries = {}
    for w, entry in rows.items():
        first, second = (entry[k] for k in PANELS)
        a = score.dual(first, second)
        summaries[w] = dict(
            **a,
            coarse=layout["estimates"][w]["robust"],
            recovered={k: entry[k].summary() for k in PANELS},
            common=score.paired(first, second),
            traces={k: entry[k].trace for k in PANELS},
        )
    order = sorted(
        layout["shortlist"], key=lambda w: (-summaries[w]["robust"], -summaries[w]["credit"], w)
    )
    nominees = dict(learned=layout["learned"], search=order[0])
    return dict(
        version="brake-refined-1",
        protocol=d.PIN,
        tables=summaries,
        order=order,
        nominations=nominees,
        integrate=sorted(set(nominees.values()) - {d.REFERENCE}),
        launches=len(rows) * len(PANELS) * len(d.loads.LOADS) * d.s.N,
    )


def read_fine(pin):
    doc = d.read(OUT, pin)
    layout = locked(doc["selection"])
    data = d.read(TAPE, doc["archive"], packed=True)
    rows = {w: {k: score.Result.unpack(a) for k, a in entry.items()} for w, entry in data.items()}
    q = refinement(layout, rows)
    if any(q[k] != doc[k] for k in q) or doc["source"] != digest(Path(__file__)):
        raise ValueError("Different resolution comparison or nominee")
    return layout, doc, rows
