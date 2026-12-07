"""Per-record feature engineering, shared by training and the stream.

``featurize_record`` is the single source of truth: it turns one raw session (a mapping
of column -> value, where values may be strings, numbers, None or absent) into a fixed
set of features plus a tuple of issue codes. ``build_features`` applies it to every row
of a DataFrame; training and streaming both go through it, so there is no second
implementation to drift.

Guarantees
----------
* Never raises. Bad input becomes NaN (or the ``"other"`` level for categoricals) plus
  an issue code.
* Stateless: nothing is learned from the data (no medians, no fitted vocabularies).
  Imputation, scaling and one-hot encoding live in the model pipeline (task 03) so they
  are fitted inside each CV fold. This is what keeps the features leakage-free.
* ``FeatureResult.features`` always has exactly the keys of ``FEATURE_COLUMNS``, in order.

Issue codes
-----------
=============================  =====  ==================================================
code                           level  meaning
=============================  =====  ==================================================
``missing:<col>``              error  value is absent, None or empty
``missing:sensor_consistency`` info   expected: ~4% missing in the data
``missing:battery_level``      info   expected: ~7% missing in the data
``bad_numeric:<col>``          error  present but not a finite number ("N/A", "-", "inf")
``out_of_range:<col>``         error  a number outside ``schema.NUMERIC_RANGES``
``bad_json:sensor_payload``    error  not valid JSON, or not a JSON object
``bad_sensor_reading``         error  a known sensor whose entry lacks numeric mean/var/n
``unknown_sensor``             error  a sensor key outside ``schema.KNOWN_SENSORS``
``bad_ts:event_ts``            error  present but not ISO 8601
``unknown_ua_format``          error  client_ua matches none of the three known formats
``ua_os_mismatch``             error  OS in client_ua differs from os_family
``ua_build_mismatch``          error  build in client_ua differs from app_build_channel
``unknown_category:<col>``     error  categorical value outside ``schema.CATEGORY_LEVELS``
``unknown_permission``         error  a permission outside ``schema.KNOWN_PERMISSIONS``
``bad_record``                 error  the input was not a mapping at all
``internal_error:<group>``     error  an unexpected bug in one feature group (safety net)
=============================  =====  ==================================================

Error-level issues mark a record as degraded; it is still scored. See ``is_error``.

Assumptions
-----------
* ``event_ts`` is UTC (the assignment says so). A timestamp without an offset is taken
  as UTC; one with an offset is converted to UTC.
* ``hour_of_day`` does not match the UTC hour of ``event_ts`` in the data (it is probably
  the device's local hour). The two are encoded separately and never reconciled.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from vigil import schema

NAN = float("nan")

# --------------------------------------------------------------------------- columns

RAW_NUMERIC: tuple[str, ...] = (
    "handshake_ms",
    "retry_count",
    "sensor_consistency",
    "session_duration_s",
    "scan_duration_ms",
    "visible_network_count",
    "battery_level",
    "storage_free_ratio",
    "ram_used_ratio",
    "process_count",
    "step_ratio",
)
LOG_FEATURES: tuple[str, ...] = (
    "log_handshake_ms",
    "log_session_duration_s",
    "log_scan_duration_ms",
    "log_step_ratio",
)
HOD_FEATURES: tuple[str, ...] = ("hod_sin", "hod_cos")
SENSOR_FEATURES: tuple[str, ...] = (
    "n_sensors",
    *(f"has_{s}" for s in schema.KNOWN_SENSORS),
    "sensor_var_mean",
    "sensor_var_min",
    "sensor_var_max",
    "sensor_n_total",
    "sensor_n_mean",
    "sensor_abs_mean_mean",
    "motion_var_mean",
)
TS_FEATURES: tuple[str, ...] = (
    "ts_hour_sin",
    "ts_hour_cos",
    "ts_dow_sin",
    "ts_dow_cos",
    "ts_is_weekend",
)


def _perm_col(name: str) -> str:
    return "perm_" + name.replace(".", "_")


PERMISSION_FEATURES: tuple[str, ...] = (
    "n_permissions",
    *(_perm_col(p) for p in schema.KNOWN_PERMISSIONS),
    "n_unknown_permissions",
    "perm_location_any",
    "perm_sensitive_count",
)
UA_NUMERIC_FEATURES: tuple[str, ...] = ("ua_major", "ua_minor", "ua_patch", "ua_version_num")

NUMERIC_FEATURES: list[str] = [
    *RAW_NUMERIC,
    *LOG_FEATURES,
    *HOD_FEATURES,
    *SENSOR_FEATURES,
    *TS_FEATURES,
    *PERMISSION_FEATURES,
    *UA_NUMERIC_FEATURES,
]
CATEGORICAL_FEATURES: list[str] = [
    "connection_type",
    "os_family",
    "app_build_channel",
    "ua_format",
    "ua_major_cat",
]
FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

UA_MAJOR_LEVELS: tuple[str, ...] = ("3", "4", "5", "6")

# ---------------------------------------------------------------------------- result


@dataclass(frozen=True)
class FeatureResult:
    features: dict[str, float | str]
    issues: tuple[str, ...]


_INFO_ISSUES = frozenset(f"missing:{c}" for c in schema.EXPECTED_MISSING)


def is_error(issue: str) -> bool:
    """True for every issue except the expected missing values (info level)."""
    return issue not in _INFO_ISSUES


# --------------------------------------------------------------------------- helpers

# Plain decimal / scientific notation only. Rejects "inf", "nan", "1_000", "0x10".
_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _clean_str(value: Any) -> str | None:
    """Stripped string, or None for None / NaN / empty."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = str(value).strip()
    return text or None


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _in_range(x: float, r: schema.Range) -> bool:
    if r.low is not None and (x < r.low or (x == r.low and not r.low_inclusive)):
        return False
    if r.high is not None and (x > r.high or (x == r.high and not r.high_inclusive)):
        return False
    return True


def _parse_numeric(raw: Mapping[str, Any], col: str, issues: list[str]) -> float:
    value = raw.get(col)
    if isinstance(value, bool):
        issues.append(f"bad_numeric:{col}")
        return NAN
    if isinstance(value, int | float):
        if isinstance(value, float) and math.isnan(value):
            issues.append(f"missing:{col}")
            return NAN
        x = float(value)
    else:
        text = _clean_str(value)
        if text is None:
            issues.append(f"missing:{col}")
            return NAN
        if not _NUMBER_RE.fullmatch(text):
            issues.append(f"bad_numeric:{col}")
            return NAN
        x = float(text)
    if not math.isfinite(x):  # e.g. "1e309" overflows to inf
        issues.append(f"bad_numeric:{col}")
        return NAN
    if not _in_range(x, schema.NUMERIC_RANGES[col]):
        issues.append(f"out_of_range:{col}")
        return NAN
    return x


def _cyclic(value: float, period: float) -> tuple[float, float]:
    if math.isnan(value):
        return NAN, NAN
    angle = 2.0 * math.pi * value / period
    return math.sin(angle), math.cos(angle)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else NAN


def _nan_features(cols: tuple[str, ...]) -> dict[str, float]:
    return dict.fromkeys(cols, NAN)


# ------------------------------------------------------------------- feature groups


def _numeric_features(raw: Mapping[str, Any], issues: list[str]) -> dict[str, float | str]:
    out: dict[str, float | str] = {c: _parse_numeric(raw, c, issues) for c in RAW_NUMERIC}
    # Heavy right tails. log1p for durations; step_ratio spans orders of magnitude near 0,
    # so log10. Validation guarantees all four are > 0 or NaN.
    out["log_handshake_ms"] = math.log1p(out["handshake_ms"])
    out["log_session_duration_s"] = math.log1p(out["session_duration_s"])
    out["log_scan_duration_ms"] = math.log1p(out["scan_duration_ms"])
    step = out["step_ratio"]
    out["log_step_ratio"] = NAN if math.isnan(step) else math.log10(step)

    # hour_of_day is cyclic (23 is next to 0). It is NOT the UTC hour of event_ts; see the
    # module docstring.
    hod = _parse_numeric(raw, "hour_of_day", issues)
    out["hod_sin"], out["hod_cos"] = _cyclic(hod, 24.0)
    return out


def _valid_reading(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return False
    if not all(_is_number(entry.get(k)) for k in ("mean", "var", "n")):
        return False
    return entry["var"] >= 0 and entry["n"] >= 0


def _sensor_features(raw: Mapping[str, Any], issues: list[str]) -> dict[str, float | str]:
    value = raw.get("sensor_payload")
    if isinstance(value, dict):
        payload: Any = value
    else:
        text = _clean_str(value)
        if text is None:
            issues.append("missing:sensor_payload")
            return _nan_features(SENSOR_FEATURES)
        try:
            payload = json.loads(text)
        except (ValueError, RecursionError):
            payload = None
    if not isinstance(payload, dict):
        issues.append("bad_json:sensor_payload")
        return _nan_features(SENSOR_FEATURES)

    readings: dict[str, dict[str, float]] = {}
    for key, entry in payload.items():
        name = str(key).strip().lower()
        if name not in schema.KNOWN_SENSORS:
            # Unknown sensors are reported but not counted, so the features keep one meaning.
            issues.append("unknown_sensor")
        elif not _valid_reading(entry):
            issues.append("bad_sensor_reading")
        else:
            readings[name] = entry

    out: dict[str, float | str] = {"n_sensors": float(len(readings))}
    for s in schema.KNOWN_SENSORS:
        out[f"has_{s}"] = 1.0 if s in readings else 0.0

    variances = [float(r["var"]) for r in readings.values()]
    counts = [float(r["n"]) for r in readings.values()]
    out["sensor_var_mean"] = _mean(variances)
    out["sensor_var_min"] = min(variances) if variances else NAN
    out["sensor_var_max"] = max(variances) if variances else NAN
    out["sensor_n_total"] = sum(counts) if counts else NAN
    out["sensor_n_mean"] = _mean(counts)
    out["sensor_abs_mean_mean"] = _mean([abs(float(r["mean"])) for r in readings.values()])
    out["motion_var_mean"] = _mean(
        [float(readings[s]["var"]) for s in schema.MOTION_SENSORS if s in readings]
    )
    return out


def _parse_ts(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        ts = value
    else:
        text = _clean_str(value)
        if text is None:
            return None
        # Python 3.11 fromisoformat accepts a trailing "Z", offsets and fractional seconds.
        ts = datetime.fromisoformat(text)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


def _ts_features(raw: Mapping[str, Any], issues: list[str]) -> dict[str, float | str]:
    # Only cyclic time-of-day and day-of-week are emitted. The absolute date / epoch is
    # deliberately NOT a feature: in production the model scores sessions that occur after
    # the training window, so it must not learn calendar position.
    value = raw.get("event_ts")
    if _clean_str(value) is None and not isinstance(value, datetime):
        issues.append("missing:event_ts")
        return _nan_features(TS_FEATURES)
    try:
        ts = _parse_ts(value)
    except (ValueError, TypeError, OverflowError):
        ts = None
    if ts is None:
        issues.append("bad_ts:event_ts")
        return _nan_features(TS_FEATURES)

    hour = ts.hour + ts.minute / 60.0
    dow = ts.weekday()  # Monday = 0
    out: dict[str, float | str] = {}
    out["ts_hour_sin"], out["ts_hour_cos"] = _cyclic(hour, 24.0)
    out["ts_dow_sin"], out["ts_dow_cos"] = _cyclic(float(dow), 7.0)
    out["ts_is_weekend"] = 1.0 if dow >= 5 else 0.0
    return out


def _permission_features(raw: Mapping[str, Any], issues: list[str]) -> dict[str, float | str]:
    value = raw.get("granted_permissions")
    if value is None or (isinstance(value, float) and math.isnan(value)):
        # Absent entirely. An empty string, by contrast, means "no permissions" (valid).
        issues.append("missing:granted_permissions")
        return _nan_features(PERMISSION_FEATURES)

    tokens = {t.strip().lower() for t in str(value).split(";")}
    tokens.discard("")
    unknown = tokens.difference(schema.KNOWN_PERMISSIONS)
    if unknown:
        issues.append("unknown_permission")

    out: dict[str, float | str] = {"n_permissions": float(len(tokens))}
    for p in schema.KNOWN_PERMISSIONS:
        out[_perm_col(p)] = 1.0 if p in tokens else 0.0
    out["n_unknown_permissions"] = float(len(unknown))
    out["perm_location_any"] = 1.0 if tokens.intersection(schema.LOCATION_PERMISSIONS) else 0.0
    out["perm_sensitive_count"] = float(len(tokens.intersection(schema.SENSITIVE_PERMISSIONS)))
    return out


# The three client_ua formats seen in the data, e.g.
#   dash:    "gcapp-4.0.8-STABLE os_a"
#   slash:   "GCApp/3.1.1 (os_c; build=stable)"
#   bracket: "OS_A GCApp v4.8.1 [stable]"
_V = r"(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)"
_UA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dash", re.compile(rf"^gcapp-{_V}-(?P<build>\w+)\s+(?P<os>\w+)$", re.I)),
    (
        "slash",
        re.compile(rf"^gcapp/{_V}\s*\(\s*(?P<os>\w+)\s*;\s*build\s*=\s*(?P<build>\w+)\s*\)$", re.I),
    ),
    ("bracket", re.compile(rf"^(?P<os>\w+)\s+gcapp\s+v{_V}\s*\[\s*(?P<build>\w+)\s*\]$", re.I)),
)


def _parse_ua(text: str) -> tuple[str, re.Match[str]] | None:
    for fmt, pattern in _UA_PATTERNS:
        m = pattern.match(text)
        if m:
            return fmt, m
    return None


def _category(raw: Mapping[str, Any], col: str, issues: list[str]) -> tuple[str, str | None]:
    """(feature level, normalised raw value or None if missing)."""
    text = _clean_str(raw.get(col))
    if text is None:
        issues.append(f"missing:{col}")
        return schema.OTHER_LEVEL, None
    norm = text.lower()
    if norm not in schema.CATEGORY_LEVELS[col]:
        issues.append(f"unknown_category:{col}")
        return schema.OTHER_LEVEL, norm
    return norm, norm


def _ua_and_category_features(raw: Mapping[str, Any], issues: list[str]) -> dict[str, float | str]:
    out: dict[str, float | str] = {}
    norm: dict[str, str | None] = {}
    for col in schema.CATEGORY_LEVELS:
        out[col], norm[col] = _category(raw, col, issues)

    out.update(_nan_features(UA_NUMERIC_FEATURES))
    out["ua_format"] = "unknown"
    out["ua_major_cat"] = schema.OTHER_LEVEL

    text = _clean_str(raw.get("client_ua"))
    if text is None:
        issues.append("missing:client_ua")
        return out
    parsed = _parse_ua(text)
    if parsed is None:
        issues.append("unknown_ua_format")
        return out

    fmt, m = parsed
    major, minor, patch = (float(m.group(k)) for k in ("major", "minor", "patch"))
    out["ua_format"] = fmt
    out["ua_major"], out["ua_minor"], out["ua_patch"] = major, minor, patch
    out["ua_version_num"] = major + minor / 10.0 + patch / 100.0
    major_str = m.group("major").lstrip("0") or "0"
    out["ua_major_cat"] = major_str if major_str in UA_MAJOR_LEVELS else schema.OTHER_LEVEL

    # Consistency checks only. In training the UA always agrees with these columns, so as
    # features they would carry no signal; as issues they flag a corrupted record.
    if norm["os_family"] is not None and m.group("os").lower() != norm["os_family"]:
        issues.append("ua_os_mismatch")
    build_col = norm["app_build_channel"]
    if build_col is not None and m.group("build").lower() != build_col:
        issues.append("ua_build_mismatch")
    return out


_GROUPS: tuple[tuple[str, tuple[str, ...], Callable[..., dict[str, float | str]]], ...] = (
    ("numeric", (*RAW_NUMERIC, *LOG_FEATURES, *HOD_FEATURES), _numeric_features),
    ("sensor_payload", SENSOR_FEATURES, _sensor_features),
    ("event_ts", TS_FEATURES, _ts_features),
    ("granted_permissions", PERMISSION_FEATURES, _permission_features),
    ("client_ua", (*UA_NUMERIC_FEATURES, *CATEGORICAL_FEATURES), _ua_and_category_features),
)


def _fallback(cols: tuple[str, ...]) -> dict[str, float | str]:
    return {c: (schema.OTHER_LEVEL if c in CATEGORICAL_FEATURES else NAN) for c in cols}


# ------------------------------------------------------------------------ public API


def featurize_record(raw: Mapping[str, Any]) -> FeatureResult:
    """Turn one raw session into features + issue codes. Never raises."""
    issues: list[str] = []
    if not isinstance(raw, Mapping):
        issues.append("bad_record")
        raw = {}

    values: dict[str, float | str] = {}
    for group, cols, fn in _GROUPS:
        group_issues: list[str] = []
        try:
            values.update(fn(raw, group_issues))
            issues.extend(group_issues)
        except Exception:  # safety net: one bad group must not kill the whole record
            values.update(_fallback(cols))
            issues.append(f"internal_error:{group}")

    features = {c: values.get(c, _fallback((c,))[c]) for c in FEATURE_COLUMNS}
    return FeatureResult(features=features, issues=tuple(dict.fromkeys(issues)))


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Apply ``featurize_record`` to every row. Returns (features, issues) indexed like df."""
    results = [featurize_record(r) for r in df.to_dict("records")]
    feats = pd.DataFrame([r.features for r in results], columns=FEATURE_COLUMNS, index=df.index)
    feats[NUMERIC_FEATURES] = feats[NUMERIC_FEATURES].astype("float64")
    feats[CATEGORICAL_FEATURES] = feats[CATEGORICAL_FEATURES].astype(object)
    issues = pd.Series([r.issues for r in results], index=df.index, name="issues", dtype=object)
    return feats, issues


def load_raw_csv(path: str | Path) -> pd.DataFrame:
    """Read a raw sessions CSV with every value as a string; "" means missing.

    Nothing is coerced (no float conversion, no "NA" -> NaN), so malformed values reach
    ``featurize_record`` intact and get a proper issue code. Use this instead of read_csv.
    """
    return pd.read_csv(path, dtype=str, keep_default_na=False)
