"""Project paths and runtime settings.

Everything resolves relative to the repository root, which is derived from this
file's location, so the working directory does not matter. Each setting can be
overridden with an environment variable; relative paths resolve against the repo root.

Environment variables:
    VIGIL_DATA_DIR         directory holding the raw CSVs (default: data/raw)
    VIGIL_MODEL_PATH       model artifact; model_meta.json is read from the same directory
                           (default: models/model.joblib)
    VIGIL_OUTPUT_DIR       all runtime output of the stream and batch scoring (default: outputs)
    VIGIL_TRANSPORT        message transport; only "local" is supported (default: local)
    VIGIL_RATE             producer messages per second, 0 = unlimited (default: 500)
    VIGIL_BATCH_SIZE       max messages per worker micro-batch (default: 64)
    VIGIL_BATCH_WAIT_MS    max wait to fill a batch before scoring what is there (default: 200)
    VIGIL_WORKER_DELAY_MS  artificial per-message worker delay, slow-consumer demo only
                           (default: 0)
    VIGIL_CRASH_AFTER      TEST HOOK, unset in normal use. The worker calls os._exit(137) right
                           after writing the output of the batch containing its N-th processed
                           message and before acking it (used by the crash + resume demo/test).

Paths and runtime settings are read by ``load_settings()`` at call time; invalid values
raise ``ConfigError`` (entry points print it as one line on stderr and exit 2).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# src/vigil/config.py -> parents[2] is the repository root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def env_path(var: str, default: Path) -> Path:
    """Return the path in env var ``var``, or ``default``.

    Relative values are resolved against PROJECT_ROOT, not the current directory.
    """
    return _path(os.environ, var, default)


def _path(env: Mapping[str, str], var: str, default: Path) -> Path:
    value = env.get(var)
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def display_path(path: Path) -> str:
    """``path`` relative to the repo root if it is inside it (for log lines), else as is."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


DATA_DIR: Path = env_path("VIGIL_DATA_DIR", PROJECT_ROOT / "data" / "raw")
TRAIN_CSV: Path = DATA_DIR / "sessions_train.csv"
STREAM_CSV: Path = DATA_DIR / "stream_sessions.csv"

MODEL_PATH: Path = env_path("VIGIL_MODEL_PATH", PROJECT_ROOT / "models" / "model.joblib")
OUTPUT_DIR: Path = env_path("VIGIL_OUTPUT_DIR", PROJECT_ROOT / "outputs")

TRANSPORTS: tuple[str, ...] = ("local",)
DEFAULT_TRANSPORT = "local"
DEFAULT_RATE = 500.0
DEFAULT_BATCH_SIZE = 64
DEFAULT_BATCH_WAIT_MS = 200.0
DEFAULT_WORKER_DELAY_MS = 0.0


class ConfigError(ValueError):
    """An environment variable has an invalid value."""


@dataclass(frozen=True)
class OutputPaths:
    """Runtime file layout under the output directory."""

    root: Path

    @property
    def stream_dir(self) -> Path:
        return self.root / "stream"

    @property
    def log(self) -> Path:
        return self.stream_dir / "log.jsonl"

    @property
    def checkpoint(self) -> Path:
        return self.stream_dir / "checkpoint.json"

    @property
    def scored(self) -> Path:
        return self.root / "scored_sessions.csv"

    @property
    def dead_letter(self) -> Path:
        return self.root / "dead_letter.jsonl"

    @property
    def producer_dead_letter(self) -> Path:
        return self.root / "producer_dead_letter.jsonl"

    @property
    def worker_metrics(self) -> Path:
        return self.root / "worker_metrics.jsonl"

    @property
    def batch_scores(self) -> Path:
        return self.root / "batch_scores.csv"


@dataclass(frozen=True)
class Settings:
    stream_csv: Path
    model_path: Path
    output_dir: Path
    transport: str
    rate: float
    batch_size: int
    batch_wait_ms: float
    worker_delay_ms: float
    crash_after: int | None

    @property
    def meta_path(self) -> Path:
        return self.model_path.parent / "model_meta.json"

    @property
    def paths(self) -> OutputPaths:
        return OutputPaths(self.output_dir)


def _number(env: Mapping[str, str], var: str, default: float, *, minimum: float) -> float:
    raw = env.get(var)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{var}={raw!r} is not a number") from None
    if not math.isfinite(value) or value < minimum:
        raise ConfigError(f"{var}={raw!r} must be a finite number >= {minimum:g}")
    return value


def _integer(env: Mapping[str, str], var: str, default: int | None, *, minimum: int) -> int | None:
    raw = env.get(var)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise ConfigError(f"{var}={raw!r} is not an integer") from None
    if value < minimum:
        raise ConfigError(f"{var}={raw!r} must be an integer >= {minimum}")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Read and validate every setting from ``env`` (default: ``os.environ``)."""
    env = os.environ if env is None else env
    transport = (env.get("VIGIL_TRANSPORT") or DEFAULT_TRANSPORT).strip().lower()
    if transport not in TRANSPORTS:
        raise ConfigError(
            f"VIGIL_TRANSPORT={env.get('VIGIL_TRANSPORT')!r}: unsupported transport "
            f"(supported: {', '.join(TRANSPORTS)})"
        )
    data_dir = _path(env, "VIGIL_DATA_DIR", PROJECT_ROOT / "data" / "raw")
    batch_size = _integer(env, "VIGIL_BATCH_SIZE", DEFAULT_BATCH_SIZE, minimum=1)
    assert batch_size is not None
    return Settings(
        stream_csv=data_dir / "stream_sessions.csv",
        model_path=_path(env, "VIGIL_MODEL_PATH", PROJECT_ROOT / "models" / "model.joblib"),
        output_dir=_path(env, "VIGIL_OUTPUT_DIR", PROJECT_ROOT / "outputs"),
        transport=transport,
        rate=_number(env, "VIGIL_RATE", DEFAULT_RATE, minimum=0),
        batch_size=batch_size,
        batch_wait_ms=_number(env, "VIGIL_BATCH_WAIT_MS", DEFAULT_BATCH_WAIT_MS, minimum=0),
        worker_delay_ms=_number(env, "VIGIL_WORKER_DELAY_MS", DEFAULT_WORKER_DELAY_MS, minimum=0),
        crash_after=_integer(env, "VIGIL_CRASH_AFTER", None, minimum=1),
    )
