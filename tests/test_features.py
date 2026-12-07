"""Tests for the per-record feature engineering in vigil.features."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import pytest

from vigil import config, schema
from vigil.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    featurize_record,
    is_error,
    load_raw_csv,
)

MALFORMED = {
    "h_001175": "missing:event_ts",
    "h_004034": "missing:event_ts",
    "h_003290": "bad_json:sensor_payload",
    "h_000748": "bad_json:sensor_payload",
    "h_002317": "bad_numeric:handshake_ms",
    "h_001300": "bad_numeric:handshake_ms",
    "h_000386": "bad_numeric:retry_count",
    "h_003196": "bad_numeric:retry_count",
}


@pytest.fixture(scope="module")
def train_df() -> pd.DataFrame:
    return load_raw_csv(config.TRAIN_CSV)


@pytest.fixture(scope="module")
def stream_df() -> pd.DataFrame:
    return load_raw_csv(config.STREAM_CSV)


@pytest.fixture(scope="module")
def stream_built(stream_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return build_features(stream_df)


def _row(df: pd.DataFrame, session_id: str) -> dict[str, Any]:
    rows = df.loc[df["session_id"] == session_id].to_dict("records")
    assert len(rows) == 1
    return rows[0]


def _errors(issues: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(i for i in issues if is_error(i))


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


# A clean record to vary in the unit tests below.
BASE: dict[str, Any] = {
    "session_id": "x",
    "account_id": "a",
    "event_ts": "2026-10-04T05:24:22.173758Z",
    "sensor_payload": '{"gyro": {"mean": -0.5, "var": 0.2, "n": 10}}',
    "granted_permissions": "sms;loc.fine",
    "client_ua": "gcapp-4.0.8-STABLE os_a",
    "handshake_ms": "33.18",
    "retry_count": "0",
    "sensor_consistency": "0.8",
    "session_duration_s": "252.26",
    "scan_duration_ms": "1355.0",
    "visible_network_count": "5",
    "battery_level": "0.29",
    "storage_free_ratio": "0.373",
    "ram_used_ratio": "0.627",
    "process_count": "93",
    "step_ratio": "0.00013",
    "hour_of_day": "5",
    "connection_type": "wifi",
    "os_family": "os_a",
    "app_build_channel": "stable",
    "noise_a": "0",
    "noise_b": "0",
    "noise_c": "0",
}


def _with(**changes: Any) -> dict[str, Any]:
    return {**BASE, **changes}


# --------------------------------------------------------------------------- schema


def test_feature_columns_partition() -> None:
    assert FEATURE_COLUMNS == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert len(set(FEATURE_COLUMNS)) == len(FEATURE_COLUMNS)


def test_raw_columns_match_files(train_df: pd.DataFrame, stream_df: pd.DataFrame) -> None:
    assert tuple(stream_df.columns) == schema.RAW_COLUMNS
    assert tuple(train_df.columns) == (*schema.RAW_COLUMNS, schema.LABEL_COLUMN)


def test_base_record_is_clean() -> None:
    assert featurize_record(BASE).issues == ()


# --------------------------------------------------------------------------- golden


def test_golden_train_row(train_df: pd.DataFrame) -> None:
    res = featurize_record(_row(train_df, "s_000000"))
    f = res.features
    assert list(f) == FEATURE_COLUMNS
    assert f["n_sensors"] == 8
    assert f["sensor_var_min"] == 0.057
    assert f["sensor_var_max"] == 1.441
    assert f["sensor_n_total"] == 215
    assert f["n_permissions"] == 3
    assert f["perm_contacts"] == 1
    assert f["ua_format"] == "dash"
    assert (f["ua_major"], f["ua_minor"], f["ua_patch"]) == (4, 0, 8)
    assert res.issues == ()


# ------------------------------------------------------------------------ client_ua


@pytest.mark.parametrize(
    ("ua", "fmt", "version"),
    [
        ("gcapp-4.0.8-STABLE os_a", "dash", (4, 0, 8)),
        ("GCApp/3.1.1 (os_a; build=stable)", "slash", (3, 1, 1)),
        ("OS_A GCApp v4.8.1 [stable]", "bracket", (4, 8, 1)),
    ],
)
def test_ua_formats(ua: str, fmt: str, version: tuple[int, int, int]) -> None:
    res = featurize_record(_with(client_ua=ua))
    f = res.features
    assert f["ua_format"] == fmt
    assert (f["ua_major"], f["ua_minor"], f["ua_patch"]) == version
    assert f["ua_version_num"] == pytest.approx(version[0] + version[1] / 10 + version[2] / 100)
    assert f["ua_major_cat"] == str(version[0])
    assert res.issues == ()


@pytest.mark.parametrize(
    ("ua", "fmt"),
    [
        ("  gcapp-4.0.8-stable   os_a \t", "dash"),
        ("GCAPP-4.0.8-Stable OS_A", "dash"),
        ("gcapp/3.1.1 ( OS_A ;  BUILD = Stable )", "slash"),
        ("GCApp/3.1.1(os_a;build=stable)", "slash"),
        ("os_a gcapp V4.8.1 [ STABLE ]", "bracket"),
        ("  OS_A   GCApp v4.8.1[stable]  ", "bracket"),
    ],
)
def test_ua_whitespace_and_case(ua: str, fmt: str) -> None:
    res = featurize_record(_with(client_ua=ua))
    assert res.features["ua_format"] == fmt
    assert res.issues == ()


@pytest.mark.parametrize("ua", ["Mozilla/5.0", "gcapp-4.0-stable os_a", "GCApp 4.0.8", "?"])
def test_ua_unknown_format(ua: str) -> None:
    res = featurize_record(_with(client_ua=ua))
    f = res.features
    assert f["ua_format"] == "unknown"
    assert f["ua_major_cat"] == "other"
    assert all(math.isnan(f[c]) for c in ("ua_major", "ua_minor", "ua_patch", "ua_version_num"))
    assert res.issues == ("unknown_ua_format",)


def test_ua_major_outside_levels() -> None:
    f = featurize_record(_with(client_ua="gcapp-9.0.0-stable os_a")).features
    assert f["ua_major"] == 9
    assert f["ua_major_cat"] == "other"


def test_ua_mismatches() -> None:
    res = featurize_record(_with(client_ua="GCApp/3.1.1 (os_b; build=beta)"))
    assert res.issues == ("ua_os_mismatch", "ua_build_mismatch")


# ---------------------------------------------------------------- other raw columns


def test_sensor_aggregates() -> None:
    payload = (
        '{"accel": {"mean": -1.0, "var": 0.4, "n": 10},'
        ' "light": {"mean": 3.0, "var": 1.0, "n": 30}}'
    )
    f = featurize_record(_with(sensor_payload=payload)).features
    assert f["n_sensors"] == 2
    assert f["has_accel"] == 1 and f["has_light"] == 1 and f["has_gyro"] == 0
    assert f["sensor_var_mean"] == pytest.approx(0.7)
    assert f["sensor_n_mean"] == 20
    assert f["sensor_abs_mean_mean"] == 2.0
    assert f["motion_var_mean"] == 0.4  # light is not a motion sensor


def test_sensor_empty_object() -> None:
    res = featurize_record(_with(sensor_payload="{}"))
    f = res.features
    assert f["n_sensors"] == 0
    assert all(f[f"has_{s}"] == 0 for s in schema.KNOWN_SENSORS)
    assert math.isnan(f["sensor_var_mean"]) and math.isnan(f["motion_var_mean"])
    assert res.issues == ()


def test_sensor_unknown_key() -> None:
    payload = '{"gyro": {"mean": 0, "var": 1, "n": 2}, "thermo": {"mean": 0, "var": 1, "n": 2}}'
    res = featurize_record(_with(sensor_payload=payload))
    assert res.features["n_sensors"] == 1
    assert res.issues == ("unknown_sensor",)


def test_timestamp_features() -> None:
    # 2026-10-04 is a Sunday; 05:24 UTC.
    f = featurize_record(BASE).features
    assert f["ts_is_weekend"] == 1
    hour = 5 + 24 / 60
    assert f["ts_hour_sin"] == pytest.approx(math.sin(2 * math.pi * hour / 24))
    assert f["ts_dow_sin"] == pytest.approx(math.sin(2 * math.pi * 6 / 7))


def test_timestamp_offset_converted_to_utc() -> None:
    a = featurize_record(_with(event_ts="2026-10-04T05:24:00Z")).features
    b = featurize_record(_with(event_ts="2026-10-04T07:24:00+02:00")).features
    assert all(a[c] == b[c] for c in ("ts_hour_sin", "ts_hour_cos", "ts_dow_sin"))


def test_bad_timestamp() -> None:
    res = featurize_record(_with(event_ts="yesterday"))
    assert math.isnan(res.features["ts_hour_sin"])
    assert res.issues == ("bad_ts:event_ts",)


def test_permissions() -> None:
    res = featurize_record(_with(granted_permissions=" SMS ; loc.coarse;sms;;vpn.admin "))
    f = res.features
    assert f["n_permissions"] == 3
    assert f["perm_sms"] == 1 and f["perm_loc_coarse"] == 1 and f["perm_loc_fine"] == 0
    assert f["n_unknown_permissions"] == 1
    assert f["perm_location_any"] == 1
    assert f["perm_sensitive_count"] == 1
    assert res.issues == ("unknown_permission",)


def test_empty_permissions_are_valid() -> None:
    res = featurize_record(_with(granted_permissions=""))
    assert res.features["n_permissions"] == 0
    assert res.issues == ()


def test_unknown_category() -> None:
    res = featurize_record(_with(connection_type=" 5G "))
    assert res.features["connection_type"] == "other"
    assert res.issues == ("unknown_category:connection_type",)


@pytest.mark.parametrize(
    ("col", "value", "issue"),
    [
        ("battery_level", "1.5", "out_of_range:battery_level"),
        ("hour_of_day", "24", "out_of_range:hour_of_day"),
        ("handshake_ms", "0", "out_of_range:handshake_ms"),
        ("retry_count", "-1", "out_of_range:retry_count"),
        ("process_count", "1_000", "bad_numeric:process_count"),
        ("battery_level", "", "missing:battery_level"),
    ],
)
def test_numeric_validation(col: str, value: str, issue: str) -> None:
    res = featurize_record(_with(**{col: value}))
    assert res.issues == (issue,)
    if col in res.features:
        assert math.isnan(res.features[col])


def test_info_vs_error() -> None:
    assert not is_error("missing:battery_level")
    assert not is_error("missing:sensor_consistency")
    assert is_error("missing:event_ts")
    assert is_error("bad_numeric:battery_level")


# --------------------------------------------------------------------- robustness

ROBUSTNESS_CASES: list[Any] = [
    {},
    dict.fromkeys(schema.RAW_COLUMNS),
    _with(sensor_payload="[]"),
    _with(sensor_payload="null"),
    _with(sensor_payload='{"gyro": 5}'),
    _with(sensor_payload='{"gyro": {"mean": "x"}}'),
    _with(sensor_payload='{"gyro": {"mean": NaN, "var": 1, "n": 1}}'),
    _with(sensor_payload="[" * 100_000),
    _with(granted_permissions=";;"),
    _with(handshake_ms="inf"),
    _with(handshake_ms="1e309"),
    _with(handshake_ms=float("inf")),
    _with(handshake_ms=True),
    _with(event_ts=12345),
    _with(client_ua=b"\xff\xfe"),
    _with(os_family=None, app_build_channel=None),
    None,
    "not a mapping",
]


@pytest.mark.parametrize("raw", ROBUSTNESS_CASES, ids=range(len(ROBUSTNESS_CASES)))
def test_never_raises(raw: Any) -> None:
    res = featurize_record(raw)
    assert list(res.features) == FEATURE_COLUMNS
    assert all(isinstance(i, str) for i in res.issues)
    assert not any(i.startswith("internal_error") for i in res.issues)


def test_permissions_only_separators() -> None:
    res = featurize_record(_with(granted_permissions=";;"))
    assert res.features["n_permissions"] == 0
    assert res.issues == ()


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "1e309", float("inf")])
def test_non_finite_numeric(value: Any) -> None:
    res = featurize_record(_with(handshake_ms=value))
    assert math.isnan(res.features["handshake_ms"])
    assert math.isnan(res.features["log_handshake_ms"])
    assert res.issues == ("bad_numeric:handshake_ms",)


@pytest.mark.parametrize("payload", ["[]", "null", '"str"', "{trunc"])
def test_bad_json_payload(payload: str) -> None:
    res = featurize_record(_with(sensor_payload=payload))
    assert res.issues == ("bad_json:sensor_payload",)
    assert math.isnan(res.features["n_sensors"])
    assert math.isnan(res.features["has_gyro"])


@pytest.mark.parametrize(
    "payload",
    ['{"gyro": 5}', '{"gyro": {"mean": "x"}}', '{"gyro": {"mean": 1, "var": -1, "n": 1}}'],
)
def test_bad_sensor_reading(payload: str) -> None:
    res = featurize_record(_with(sensor_payload=payload))
    assert res.features["n_sensors"] == 0
    assert res.issues == ("bad_sensor_reading",)


# --------------------------------------------------------------------- real files


@pytest.mark.parametrize(("session_id", "issue"), sorted(MALFORMED.items()))
def test_malformed_stream_rows(stream_df: pd.DataFrame, session_id: str, issue: str) -> None:
    res = featurize_record(_row(stream_df, session_id))
    assert _errors(res.issues) == (issue,)


def test_stream_only_malformed_rows_have_errors(
    stream_df: pd.DataFrame, stream_built: tuple[pd.DataFrame, pd.Series]
) -> None:
    _, issues = stream_built
    has_error = issues.map(lambda t: bool(_errors(t)))
    assert set(stream_df.loc[has_error, "session_id"]) == set(MALFORMED)


def test_train_has_no_errors(train_df: pd.DataFrame) -> None:
    feats, issues = build_features(train_df)
    assert issues.map(_errors).map(len).sum() == 0
    assert list(feats.columns) == FEATURE_COLUMNS
    assert feats.index.equals(train_df.index)
    assert all(feats[c].dtype == "float64" for c in NUMERIC_FEATURES)


def test_parity_build_vs_record(
    stream_df: pd.DataFrame, stream_built: tuple[pd.DataFrame, pd.Series]
) -> None:
    feats, issues = stream_built
    sample = stream_df.sample(n=200, random_state=0)
    # Include the malformed rows too: parity matters most on the NaN paths.
    sample = pd.concat([sample, stream_df[stream_df["session_id"].isin(MALFORMED)]])
    for idx, row in zip(sample.index, sample.to_dict("records"), strict=True):
        res = featurize_record(row)
        built = feats.loc[idx]
        assert all(_same(built[c], res.features[c]) for c in FEATURE_COLUMNS), idx
        assert issues.loc[idx] == res.issues


def test_deterministic(stream_df: pd.DataFrame) -> None:
    row = _row(stream_df, "h_003290")
    a, b = featurize_record(row), featurize_record(row)
    assert a.issues == b.issues
    assert all(_same(a.features[c], b.features[c]) for c in FEATURE_COLUMNS)
    head = stream_df.head(300)
    f1, i1 = build_features(head)
    f2, i2 = build_features(head)
    pd.testing.assert_frame_equal(f1, f2)
    assert i1.equals(i2)
