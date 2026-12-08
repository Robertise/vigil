"""Fast unit tests for the analysis helpers (no full run)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vigil import analysis


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "session_id": ["s1", "s2"],
            "handshake_ms": ["120", "88.5"],
            "retry_count": ["0", "3"],
            "event_ts": ["2026-09-01T01:00:00Z", "2026-09-01T13:00:00Z"],
            "sensor_payload": ['{"accel":{"mean":1}}', "abcd"],
        }
    )


@pytest.mark.parametrize(
    ("column", "fn", "expected"),
    [
        ("handshake_ms", analysis.corrupt_handshake, ["N/A", "N/A"]),
        ("retry_count", analysis.corrupt_retry, ["-", "-"]),
        ("event_ts", analysis.corrupt_event_ts, ["", ""]),
        ("sensor_payload", analysis.corrupt_payload, ['{"accel":{', "ab"]),
    ],
)
def test_corruptions_change_only_their_column(column, fn, expected) -> None:
    df = _frame()
    before = df.copy()
    out = fn(df)
    assert list(out[column]) == expected
    others = [c for c in df.columns if c != column]
    pd.testing.assert_frame_equal(out[others], before[others])
    pd.testing.assert_frame_equal(df, before)  # input untouched
    assert analysis.CORRUPTIONS[column][1] is fn


def test_night_hours() -> None:
    hour = analysis.utc_hour
    assert [analysis.is_night(h) for h in (19, 20, 5, 6, None)] == [False, True, True, False, None]
    assert analysis.is_night(hour("2026-09-01T19:59:59Z")) is False
    assert analysis.is_night(hour("2026-09-01T20:00:00Z")) is True
    assert analysis.is_night(hour("2026-09-01T05:30:00Z")) is True
    assert analysis.is_night(hour("2026-09-01T06:00:00Z")) is False
    assert hour("2026-09-01T07:00:00+02:00") == 5  # converted to UTC first
    assert analysis.is_night(hour("2026-09-01T07:00:00+02:00")) is True
    assert hour("not a time") is None and hour("") is None
    s = analysis.night_series(
        pd.Series(["2026-09-01T21:00:00Z", "garbage", "2026-09-01T12:00:00Z"])
    )
    assert s.iloc[0] == 1.0 and np.isnan(s.iloc[1]) and s.iloc[2] == 0.0


def test_group_metrics_toy() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.4, 0.6, 0.2, 0.1, 0.05])
    m = analysis.group_metrics(y, s, threshold=0.5, accounts=2)
    # Ranking 1,0,1,0,0,0: AP = (1/1 + 2/3) / 2
    assert m["pr_auc"] == pytest.approx((1 + 2 / 3) / 2)
    assert m["roc_auc"] == pytest.approx(7 / 8)
    assert (m["flagged"], m["tp"], m["fp"]) == (2, 1, 1)
    assert m["recall"] == 0.5 and m["precision"] == 0.5 and m["fpr"] == 0.25
    assert (m["accounts"], m["rows"], m["positives"]) == (2, 6, 2)
    assert m["base_rate"] == pytest.approx(1 / 3)

    one_class = analysis.group_metrics(np.zeros(3), np.array([0.1, 0.7, 0.2]), 0.5)
    assert one_class["roc_auc"] is None and one_class["pr_auc"] is None
    assert one_class["recall"] is None and one_class["fpr"] == pytest.approx(1 / 3)


def test_between_account_share() -> None:
    groups = pd.Series(np.repeat([f"a{i}" for i in range(50)], 40))
    constant = pd.Series(np.repeat(np.arange(50, dtype=float), 40))
    assert analysis.between_account_share(constant, groups) == pytest.approx(1.0)
    noise = pd.Series(np.random.default_rng(0).normal(size=len(groups)))
    assert analysis.between_account_share(noise, groups) < 0.05
