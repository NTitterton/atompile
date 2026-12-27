"""Fetch public AtomPile tables using the checkout's checked release registries."""

import argparse

import download_experiments
import download_v1

from atompile import tables
from atompile.tables import DEFAULT, PUBLIC, Snapshot, choose, path_for

__all__ = ["DEFAULT", "PUBLIC", "Snapshot", "choose", "path_for", "obtain", "releases"]


def releases():
    out = {}
    for registry in (download_v1, download_experiments):
        ready, index = registry.inventory()
        for name, ref in ready.items():
            if ref["repo_type"] == "dataset":
                if name in out:
                    raise ValueError("Duplicate release")
                out[name] = ref, index[name]["sha256"]
    return out


def obtain(name, **options):
    # The release builder needs new entries before they appear in the wheel's guide.
    return tables.restore(name, *releases()[name], **options)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    refs = releases()
    tables.configure(p, choices=sorted(refs))
    args = p.parse_args()
    try:
        tables.run(args, obtain)
    except (OSError, RuntimeError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
