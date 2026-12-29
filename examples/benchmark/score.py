"""Run the local practice scorer with Python 3.11+ and no installed dependencies."""

import sys
from pathlib import Path

if __name__ == "__main__":
    path = Path(__file__).resolve().parent
    sys.path.insert(0, str(path.parent.parent / "src"))
    from atompile.practice import main

    main(path)
