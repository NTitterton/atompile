"""Exceptions for force labels in the immutable v1 source snapshots."""

QUARANTINE = ("ani2x",)


def trusted(source):
    return source not in QUARANTINE
