"""Raw-data schema: column names, known vocabularies and validation ranges.

Constants only. These are fixed by inspecting the data and the assignment, never fitted
from the data at run time, so importing this module has no side effects and no leakage.
"""

from __future__ import annotations

from typing import NamedTuple

# The 24 input columns, in file order. The training file has these plus LABEL_COLUMN.
RAW_COLUMNS: tuple[str, ...] = (
    "session_id",
    "account_id",
    "event_ts",
    "sensor_payload",
    "granted_permissions",
    "client_ua",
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
    "hour_of_day",
    "connection_type",
    "os_family",
    "app_build_channel",
    "noise_a",
    "noise_b",
    "noise_c",
)

LABEL_COLUMN = "label"
ID_COLUMNS: tuple[str, ...] = ("session_id", "account_id")

KNOWN_SENSORS: tuple[str, ...] = ("accel", "gyro", "mag", "grav", "rot", "prox", "baro", "light")
# Sensors that describe device motion; their variance is summarised separately.
MOTION_SENSORS: tuple[str, ...] = ("accel", "gyro", "rot", "grav")

# The 10 permissions that appear in the data.
KNOWN_PERMISSIONS: tuple[str, ...] = (
    "accounts",
    "camera",
    "contacts",
    "loc.coarse",
    "loc.fine",
    "net.state",
    "phone.state",
    "sms",
    "storage.read",
    "wifi.state",
)
LOCATION_PERMISSIONS: tuple[str, ...] = ("loc.coarse", "loc.fine")
SENSITIVE_PERMISSIONS: tuple[str, ...] = ("sms", "contacts", "accounts", "phone.state")

# Allowed levels per categorical column (after strip + lowercase). Anything else -> OTHER_LEVEL.
CATEGORY_LEVELS: dict[str, tuple[str, ...]] = {
    "connection_type": ("wifi", "cellular", "ethernet", "unknown"),
    "os_family": ("os_a", "os_b", "os_c"),
    "app_build_channel": ("stable", "beta", "internal"),
}
OTHER_LEVEL = "other"

# Raw columns that are not model inputs in any form, with the reason.
# os_family / app_build_channel are NOT here: they are kept as categoricals even though
# client_ua repeats them, and the UA copy is only used as a consistency check.
DROPPED_COLUMNS: dict[str, str] = {
    "session_id": "unique per row, carries no signal; a model could only memorise it",
    "account_id": (
        "stream accounts never appear in training, so it cannot generalise; "
        "used only as the grouping key for cross-validation"
    ),
    "noise_a": "excluded pending ablation in task 03",
    "noise_b": "excluded pending ablation in task 03",
    "noise_c": "excluded pending ablation in task 03",
}


class Range(NamedTuple):
    """Valid interval for a numeric column. None means unbounded on that side."""

    low: float | None
    high: float | None
    low_inclusive: bool = True
    high_inclusive: bool = True


_RATIO = Range(0.0, 1.0)
_COUNT = Range(0.0, None)
_POSITIVE = Range(0.0, None, low_inclusive=False)

NUMERIC_RANGES: dict[str, Range] = {
    "handshake_ms": _POSITIVE,
    "retry_count": _COUNT,
    "sensor_consistency": _RATIO,
    "session_duration_s": _POSITIVE,
    "scan_duration_ms": _POSITIVE,
    "visible_network_count": _COUNT,
    "battery_level": _RATIO,
    "storage_free_ratio": _RATIO,
    "ram_used_ratio": _RATIO,
    "process_count": _COUNT,
    "step_ratio": _POSITIVE,
    "hour_of_day": Range(0.0, 23.0),
}

# Columns whose absence is normal in the data (documented in the assignment).
EXPECTED_MISSING: tuple[str, ...] = ("sensor_consistency", "battery_level")
