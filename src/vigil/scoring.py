"""Scoring core shared by the stream worker and batch scoring: one code path for both.

``load_model`` refuses an artifact it cannot trust (each check fails with its own
``ModelLoadError`` message). ``score_frame`` turns raw records (strings, ``load_raw_csv``
semantics) into one output row per record. ``write_scored_rows`` writes those rows the same
way everywhere (scores with full ``repr`` precision).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from vigil import schema
from vigil.features import build_features, is_error

SCORED_COLUMNS: tuple[str, ...] = (
    "session_id",
    "account_id",
    "event_ts",
    "risk_score",
    "is_flagged",
    "threshold",
    "status",
    "issues",
    "needs_review",
    "model_version",
    "scored_at",
    "latency_ms",
)

# needs_review: these fields carry the model's strongest signals (consistency, handshake,
# retries, the sensor aggregates). When one is unreadable the imputer fills a typical value,
# so a low score is not evidence of a normal session: a person should look at it.
REVIEW_SUFFIXES: tuple[str, ...] = (
    ":handshake_ms",
    ":retry_count",
    ":sensor_consistency",
    ":sensor_payload",
)
REVIEW_CODES: frozenset[str] = frozenset({"bad_sensor_reading", "unknown_sensor"})

# A fixed, valid raw record (shaped like the stream data). Check 7 of ``load_model`` scores it.
CANARY_RECORD: dict[str, str] = {
    "session_id": "canary_000",
    "account_id": "canary",
    "event_ts": "2026-09-01T01:01:53.087714Z",
    "sensor_payload": (
        '{"grav":{"mean":1.3,"var":0.702,"n":16},"accel":{"mean":0.4,"var":1.231,"n":27},'
        '"prox":{"mean":1.23,"var":0.522,"n":48},"light":{"mean":-1.06,"var":1.007,"n":16}}'
    ),
    "granted_permissions": "camera;loc.coarse;loc.fine;storage.read",
    "client_ua": "OS_A GCApp v4.8.1 [stable]",
    "handshake_ms": "66.82",
    "retry_count": "1",
    "sensor_consistency": "0.82",
    "session_duration_s": "442.32",
    "scan_duration_ms": "476.13",
    "visible_network_count": "13",
    "battery_level": "0.251",
    "storage_free_ratio": "0.576",
    "ram_used_ratio": "0.183",
    "process_count": "129",
    "step_ratio": "0.00015",
    "hour_of_day": "10",
    "connection_type": "cellular",
    "os_family": "os_a",
    "app_build_channel": "stable",
    "noise_a": "-1.219",
    "noise_b": "64.64",
    "noise_c": "2.498",
}


class ModelLoadError(Exception):
    """The model artifact is missing, corrupted or incompatible."""


@dataclass(frozen=True)
class LoadedModel:
    pipeline: Any
    meta: dict[str, Any]
    threshold: float
    model_version: str
    path: Path


def utc_now_iso() -> str:
    """Current UTC time, ISO 8601 with milliseconds and a ``Z`` suffix."""
    return iso_ms(datetime.now(UTC))


def iso_ms(ts: datetime) -> str:
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z"


def parse_iso(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _major_minor(version: str) -> tuple[str, ...]:
    return tuple(str(version).split(".")[:2])


def load_model(path: str | Path) -> LoadedModel:
    """Load and verify the artifact at ``path`` (meta: ``model_meta.json`` next to it)."""
    path = Path(path)
    meta_path = path.parent / "model_meta.json"

    # 1. both files exist
    if not path.is_file():
        raise ModelLoadError(f"model file not found: {path}")
    if not meta_path.is_file():
        raise ModelLoadError(f"model metadata not found: {meta_path}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelLoadError(f"model metadata unreadable: {meta_path}: {exc}") from None
    if not isinstance(meta, dict):
        raise ModelLoadError(f"model metadata is not a JSON object: {meta_path}")

    # 2. checksum BEFORE unpickling: never unpickle bytes we cannot vouch for
    expected = meta.get("artifact_sha256")
    actual = _sha256(path)
    if actual != expected:
        raise ModelLoadError(
            f"model checksum mismatch: sha256 {actual} != meta artifact_sha256 {expected} ({path})"
        )

    # 3. sklearn version: a different major.minor may unpickle into a different model
    trained = str((meta.get("versions") or {}).get("sklearn", ""))
    installed = sklearn.__version__
    if _major_minor(installed) != _major_minor(trained):
        raise ModelLoadError(
            f"scikit-learn version mismatch: installed {installed}, model trained with "
            f"{trained or 'unknown'} (major.minor must match)"
        )
    if installed != trained:
        warnings.warn(
            f"scikit-learn patch version differs: installed {installed}, trained {trained}",
            RuntimeWarning,
            stacklevel=2,
        )

    # 4. unpickle
    try:
        pipeline = joblib.load(path)
    except Exception as exc:  # any unpickling failure is a load failure
        raise ModelLoadError(f"model file could not be unpickled: {path}: {exc!r}") from None
    if not hasattr(pipeline, "predict_proba"):
        raise ModelLoadError(f"model object {type(pipeline).__name__} has no predict_proba")

    # 5. feature columns match the meta
    try:
        columns = list(pipeline.named_steps["featurize"].output_columns())
    except Exception as exc:
        raise ModelLoadError(f"model has no usable 'featurize' step: {exc!r}") from None
    if columns != list(meta.get("feature_columns") or []):
        raise ModelLoadError(
            "model feature columns differ from meta feature_columns "
            f"({len(columns)} vs {len(meta.get('feature_columns') or [])} columns)"
        )

    # 6. threshold
    threshold = meta.get("threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, int | float)
        or not math.isfinite(threshold)
        or not 0.0 < threshold < 1.0
    ):
        raise ModelLoadError(f"meta threshold {threshold!r} is not a finite number in (0, 1)")

    model = LoadedModel(
        pipeline=pipeline,
        meta=meta,
        threshold=float(threshold),
        model_version=str(meta.get("model_version", "unknown")),
        path=path,
    )

    # 7. canary
    try:
        proba = np.asarray(pipeline.predict_proba(pd.DataFrame([CANARY_RECORD])))
        score = float(proba[0, 1])
    except Exception as exc:
        raise ModelLoadError(f"canary record could not be scored: {exc!r}") from None
    if proba.shape != (1, 2) or not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ModelLoadError(f"canary record scored {score!r}, not a probability")
    return model


def needs_review(is_flagged: int, issues: tuple[str, ...]) -> int:
    """1 if a low score cannot be trusted because a key field was unreadable (see above)."""
    if is_flagged:
        return 0
    for code in issues:
        if is_error(code) and (code.endswith(REVIEW_SUFFIXES) or code in REVIEW_CODES):
            return 1
    return 0


def score_frame(model: LoadedModel, raw: pd.DataFrame) -> pd.DataFrame:
    """Score raw records (``schema.RAW_COLUMNS`` as strings). One output row per input row.

    Probabilities come from the artifact itself (raw records in); issue codes come from
    ``build_features``, the same per-record function the artifact runs inside.
    """
    raw = raw.reset_index(drop=True)
    if len(raw) == 0:
        return pd.DataFrame(columns=list(SCORED_COLUMNS))
    proba = np.asarray(model.pipeline.predict_proba(raw), dtype="float64")[:, 1]
    _, issues = build_features(raw)
    scored_at = utc_now_iso()

    flagged = (proba >= model.threshold).astype(int)
    status = ["degraded" if any(is_error(c) for c in iss) else "ok" for iss in issues]
    review = [needs_review(int(f), tuple(iss)) for f, iss in zip(flagged, issues, strict=True)]
    return pd.DataFrame(
        {
            "session_id": raw["session_id"].astype(str).to_numpy(),
            "account_id": raw["account_id"].astype(str).to_numpy(),
            "event_ts": raw["event_ts"].astype(str).to_numpy(),
            "risk_score": proba,
            "is_flagged": flagged,
            "threshold": model.threshold,
            "status": status,
            "issues": [";".join(iss) for iss in issues],
            "needs_review": np.asarray(review, dtype=int),
            "model_version": model.model_version,
            "scored_at": scored_at,
            "latency_ms": np.nan,
        },
        columns=list(SCORED_COLUMNS),
    )


def _cell(column: str, value: Any) -> str:
    if column in ("risk_score", "threshold"):
        return repr(float(value))  # full precision, no rounding
    if column in ("is_flagged", "needs_review"):
        return str(int(value))
    if column == "latency_ms":
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        return str(int(round(float(value))))
    return str(value)


def write_scored_rows(fh: IO[str], frame: pd.DataFrame, header: bool) -> None:
    """Write ``frame`` (columns ``SCORED_COLUMNS``) as CSV rows to an open text file."""
    writer = csv.writer(fh, lineterminator="\n")
    if header:
        writer.writerow(SCORED_COLUMNS)
    for rec in frame[list(SCORED_COLUMNS)].itertuples(index=False):
        writer.writerow([_cell(c, v) for c, v in zip(SCORED_COLUMNS, rec, strict=True)])


def raw_row(obj: dict[str, Any]) -> dict[str, str]:
    """A decoded message -> one raw record: every RAW_COLUMN, absent/null -> "", extras ignored."""
    row: dict[str, str] = {}
    for col in schema.RAW_COLUMNS:
        value = obj.get(col)
        if value is None:
            row[col] = ""
        elif isinstance(value, str):
            row[col] = value
        elif isinstance(value, dict | list):
            row[col] = json.dumps(value)  # e.g. sensor_payload sent as an object, not a string
        else:
            row[col] = str(value)
    return row
