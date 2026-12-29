"""Locate complete, uniquely named snapshots across user-supplied directories."""

from __future__ import annotations

from pathlib import Path, PurePosixPath


class Storage:
    """One whole snapshot per device, keeping the original manifest checks.

    Resolves the first path component only. Once selected, all children of
    that snapshot come from the same directory. Nothing is merged or written.
    """

    def __init__(self, *roots: Path):
        self.roots = tuple(root.resolve(strict=True) for root in roots)
        if (
            not self.roots
            or len(set(self.roots)) != len(self.roots)
            or any(not r.is_dir() for r in self.roots)
        ):
            raise ValueError("Expected distinct snapshot roots")

    def __truediv__(self, key: str) -> Path:
        if not isinstance(key, str) or "\\" in key:
            raise ValueError("Invalid local snapshot path")
        path = PurePosixPath(key)
        if not path.parts or path.is_absolute() or ".." in path.parts or path.as_posix() != key:
            raise ValueError("Invalid local snapshot path")
        name, *suffix = path.parts
        matches = []
        for root in self.roots:
            candidate = root / name
            if candidate.is_symlink():
                raise ValueError(f"Unexpected linked snapshot directory {name}")
            if candidate.exists():
                if not candidate.is_dir():
                    raise ValueError(f"Expected snapshot directory {name}")
                matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(f"Expected one snapshot directory {name}, found {len(matches)}")
        answer = matches[0]
        for part in suffix:
            answer /= part
            if answer.is_symlink():
                raise ValueError(f"Unexpected link within {name}")
        return answer


def folders(first: Path, additional: list[Path]):
    """Preserve ordinary single-directory semantics when no extra disk is supplied."""
    return Storage(first, *additional) if additional else first
