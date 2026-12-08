"""CLI entrypoint for running a single ETA0 episode (wraps ``eta0.run:main``)."""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eta0.run import main

if __name__ == "__main__":
    main()
