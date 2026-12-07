"""Project paths.

Everything resolves relative to the repository root, which is derived from this
file's location, so the working directory does not matter. Each setting can be
overridden with an environment variable; relative values resolve against the repo root.

Environment variables:
    VIGIL_DATA_DIR  directory holding the raw CSVs (default: data/raw)
"""

from __future__ import annotations

import os
from pathlib import Path

# src/vigil/config.py -> parents[2] is the repository root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def env_path(var: str, default: Path) -> Path:
    """Return the path in env var ``var``, or ``default``.

    Relative values are resolved against PROJECT_ROOT, not the current directory.
    """
    value = os.environ.get(var)
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


DATA_DIR: Path = env_path("VIGIL_DATA_DIR", PROJECT_ROOT / "data" / "raw")
TRAIN_CSV: Path = DATA_DIR / "sessions_train.csv"
STREAM_CSV: Path = DATA_DIR / "stream_sessions.csv"
