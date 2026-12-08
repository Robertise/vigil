"""``vigil.verify`` on a small stream file (no Redis, no full run)."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from vigil import config, verify
from vigil.features import load_raw_csv
from vigil.scoring import load_model, score_frame, write_scored_rows

MALFORMED_ID = "h_003290"  # bad_json:sensor_payload


@pytest.fixture(scope="module")
def model():
    return load_model(config.MODEL_PATH)


@pytest.fixture
def run(tmp_path: Path, model) -> tuple[Path, Path]:
    """(stream csv, output dir): 30 stream rows incl. a malformed one, scored as a run would."""
    raw = load_raw_csv(config.STREAM_CSV)
    small = raw.head(29)
    small = pd.concat([small, raw[raw["session_id"] == MALFORMED_ID]], ignore_index=True)
    assert len(small) == 30 and small["session_id"].is_unique
    stream = tmp_path / "stream.csv"
    small.to_csv(stream, index=False)
    out = tmp_path / "out"
    out.mkdir()
    scored = score_frame(model, small)
    scored["latency_ms"] = 12.0
    with (out / "scored_sessions.csv").open("w", encoding="utf-8", newline="") as fh:
        write_scored_rows(fh, scored, header=True)
    return stream, out


def _rows(out: Path) -> list[list[str]]:
    with (out / "scored_sessions.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


def _write(out: Path, rows: list[list[str]]) -> None:
    with (out / "scored_sessions.csv").open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(rows)


def _status(report: verify.Report) -> dict[str, bool]:
    return {c.name: c.passed for c in report.checks}


def test_untouched_run_passes(run, model, monkeypatch, capsys) -> None:
    stream, out = run
    report = verify.verify(stream, out, model)
    assert _status(report) == dict.fromkeys(
        ("columns", "complete", "unique", "no_extra", "dead_letters", "parity"), True
    )
    assert "1 degraded" in report.summary and report.degraded[0]["session_id"] == MALFORMED_ID

    monkeypatch.setattr(verify, "load_settings", _settings_for(stream, out))
    assert verify.main([]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1] == "verify: PASS (6/6 checks)"


def _settings_for(stream: Path, out: Path):
    from dataclasses import replace

    from vigil.config import load_settings

    return lambda: replace(load_settings({"VIGIL_OUTPUT_DIR": str(out)}), stream_csv=stream)


def test_deleted_row_fails_complete(run, model) -> None:
    stream, out = run
    rows = _rows(out)
    _write(out, rows[:5] + rows[6:])
    status = _status(verify.verify(stream, out, model))
    assert status["complete"] is False and status["dead_letters"] is False
    assert status["unique"] and status["parity"]


def test_duplicated_row_fails_unique(run, model) -> None:
    stream, out = run
    rows = _rows(out)
    _write(out, rows + [rows[3]])
    status = _status(verify.verify(stream, out, model))
    assert status["unique"] is False and status["complete"] and status["parity"]


def test_score_change_fails_parity(run, model) -> None:
    stream, out = run
    rows = _rows(out)
    i = rows[0].index("risk_score")
    rows[7][i] = repr(float(rows[7][i]) + 1e-6)
    _write(out, rows)
    report = verify.verify(stream, out, model)
    assert _status(report)["parity"] is False
    assert not report.ok and report.lines()[-1] == "verify: FAIL (5/6 checks)"


def test_issues_change_fails_parity(run, model) -> None:
    stream, out = run
    rows = _rows(out)
    rows[2][rows[0].index("issues")] = "missing:handshake_ms"
    _write(out, rows)
    assert _status(verify.verify(stream, out, model))["parity"] is False


def test_missing_scored_file_exits_2(run, monkeypatch, capsys) -> None:
    stream, out = run
    (out / "scored_sessions.csv").unlink()
    monkeypatch.setattr(verify, "load_settings", _settings_for(stream, out))
    assert verify.main([]) == 2
    assert "not found; run make stream first" in capsys.readouterr().err
