"""Frozen design family. Split by the entire shaft before producing any measurements."""

from .geometry import Bearing, Tube

REGISTERS = (0.0, 0.35, 0.7, 1.05)
SLEEVES = {"A": (6, 8, 10, 12, 14), "Z": (4, 5, 6, 7, 8)}
SPLITS = ("train", "validation", "test")
# Interleave held-out sizes across both rim types. All sleeves and probes stay with their shaft.
VALIDATION = {"A6x17", "A12x17", "A17x17", "Z11x11", "Z16x11", "Z23x11", "Z29x11"}
TEST = {"A8x17", "A11x17", "A15x17", "Z9x11", "Z14x11", "Z19x11", "Z25x11", "Z30x11"}


def split_for(shaft: Tube) -> str:
    if shaft.key in VALIDATION:
        return "validation"
    if shaft.key in TEST:
        return "test"
    return "train"


def shafts():
    for i in range(5, 19):
        yield Tube("A", i, 17)
    for i in range(8, 32):
        yield Tube("Z", i, 11)


def choices(shaft: Tube, *, fresh=False):
    # Explore intermediate axial offsets outside the measured grid at inference.
    offsets = (0.175, 0.525, 0.875) if fresh else REGISTERS
    for kind, lengths in SLEEVES.items():
        if fresh and kind == "A":
            lengths = (7, 9, 11, 13)
        for n in range(6, 45):
            gap = Tube(kind, n, lengths[0]).radius - shaft.radius
            if 2.95 <= gap <= 4.15:
                for bands in lengths:
                    for register in offsets:
                        yield Bearing(shaft, Tube(kind, n, bands), register)


def catalog(split=None):
    if split is not None and split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}")
    for shaft in shafts():
        if split is None or split_for(shaft) == split:
            yield from choices(shaft)
