"""Reproduce the five-way selectors without a GPT-OSS or Torch installation."""

from atompile import resources

from . import cycle_exam
from .cycle_picker import CyclePicker

POLICIES = {
    "screen": "34d55307d05678a4170e38ce67583b5823c00be52489d97b06945fca1f9e0287",
    "joint": "bf0e35a9262f328a527ac6898eeb7b539e1f5f1fc9145be1c231ca0c7487ee38",
}
GRADES = "7855df918edfd6a58c133ba357b012481b2cbe652ab0d1154313e24cd1b87afa"


def path(name):
    if name not in POLICIES:
        raise ValueError("Unknown five-way selector")
    return resources.GEAR_LOOKUP.with_name(f"cycle-{name}.safetensors")


def load(name):
    return CyclePicker.open(path(name), branch=name, sha256=POLICIES[name])


def submit(name):
    rows = cycle_exam.questions()
    if name in cycle_exam.POLICIES:
        return cycle_exam.controls(name, rows)
    return cycle_exam.learned(load(name), rows)


def score(candidate, against=None):
    from . import cycle_report

    return cycle_report.submitted(
        cycle_exam.questions(),
        candidate,
        against,
        resources.SNAPSHOTS.with_name("shortlist-grades.csv.gz"),
        GRADES,
    )
