"""Direct comparisons after all 1,129 oriented completions have fine observations."""

from __future__ import annotations

from pathlib import Path

from . import eight_finals as verify
from . import rim_survey as survey

d, pair = survey.d, verify.pair
loads, keys, join = verify.loads, verify.keys, verify.join
OUT = Path("reports/survey-contact.json")
TAPE = d.archive(OUT)
LIMIT = pair.LIMIT
ARMS = ("full", "matched")


def selected(study):
    entries = study["nominations"]
    if set(entries) != set(ARMS) or set(study["prior"]) != {"learned", "search"}:
        raise ValueError("Missing signed roles")
    full, matched = (entries[k] for k in ARMS)
    if len(survey.previous.edits(full)) != 2:
        raise ValueError("Full search takes two changes")
    if matched is not None and len(survey.previous.edits(matched)) not in (1, 2):
        raise ValueError("Expected an edited rim")
    chosen = sorted({w for w in entries.values() if w is not None})
    if not set(chosen) <= set(study["tables"]) or (
        matched is not None and not study["tables"][matched]["qualified"]
    ):
        raise ValueError("Unqualified candidate")
    return chosen


def roster(study):
    return sorted(set(selected(study)) - set(study["prior"].values()))


def grade(reference, earlier, fresh, study):
    if sorted(fresh) != roster(study) or set(earlier) != set(study["prior"].values()) - {
        d.REFERENCE
    }:
        raise ValueError("Different earlier or newly nominated gear")
    original = pair.outcomes(reference)
    if original["robust"] != 81 or original["labels"]["nominal"] != 111:
        raise ValueError("Changed reference outcomes")
    all_rows = {**earlier, **fresh}
    names = selected(study)
    profiles = {w: pair.outcomes(all_rows[w]) for w in names}
    checks = {}
    for arm, w in study["nominations"].items():
        checks[arm] = (
            None
            if w is None
            else pair.assess(w, reference, all_rows[w], original, profiles[w], study["tables"][w])
        )
    return dict(
        reference=d.REFERENCE,
        control_profile=original,
        profiles=profiles,
        evaluation=checks,
        joint={k: None if v is None else v["joint"]["both"] for k, v in checks.items()},
        reused_names=sorted(set(names) & set(earlier)),
    )
