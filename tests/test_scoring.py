"""Tests for the scoring core: model loading checks and score_frame on the stream file."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import joblib
import pandas as pd
import pytest
import sklearn

from vigil import config, features
from vigil.scoring import (
    CANARY_RECORD,
    SCORED_COLUMNS,
    LoadedModel,
    ModelLoadError,
    load_model,
    needs_review,
    raw_row,
    score_frame,
    write_scored_rows,
)

DEGRADED = {
    "h_001175": "missing:event_ts",
    "h_004034": "missing:event_ts",
    "h_003290": "bad_json:sensor_payload",
    "h_000748": "bad_json:sensor_payload",
    "h_002317": "bad_numeric:handshake_ms",
    "h_001300": "bad_numeric:handshake_ms",
    "h_000386": "bad_numeric:retry_count",
    "h_003196": "bad_numeric:retry_count",
}
NEEDS_REVIEW = {"h_002317", "h_001300", "h_003290", "h_000748", "h_000386", "h_003196"}


@pytest.fixture(scope="module")
def model() -> LoadedModel:
    return load_model(config.MODEL_PATH)


@pytest.fixture(scope="module")
def stream_scores(model: LoadedModel) -> pd.DataFrame:
    return score_frame(model, features.load_raw_csv(config.STREAM_CSV))


def _copy_model(tmp_path: Path) -> tuple[Path, Path]:
    model_path = tmp_path / "model.joblib"
    meta_path = tmp_path / "model_meta.json"
    shutil.copyfile(config.MODEL_PATH, model_path)
    shutil.copyfile(config.MODEL_PATH.parent / "model_meta.json", meta_path)
    return model_path, meta_path


def _patch_meta(meta_path: Path, **changes: object) -> None:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(changes)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- load_model


def test_load_model_committed_artifact(model: LoadedModel) -> None:
    assert model.model_version == model.meta["model_version"]
    assert 0 < model.threshold < 1


def test_check1_missing_model_file(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="model file not found"):
        load_model(tmp_path / "model.joblib")


def test_check1_missing_meta(tmp_path: Path) -> None:
    model_path, meta_path = _copy_model(tmp_path)
    meta_path.unlink()
    with pytest.raises(ModelLoadError, match="model metadata not found"):
        load_model(model_path)


def test_check2_checksum_before_unpickling(tmp_path: Path, monkeypatch) -> None:
    model_path, _ = _copy_model(tmp_path)
    data = bytearray(model_path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    model_path.write_bytes(bytes(data))

    def no_unpickle(*args, **kwargs):  # the check must come first
        raise AssertionError("joblib.load called before the checksum check")

    monkeypatch.setattr(joblib, "load", no_unpickle)
    with pytest.raises(ModelLoadError, match="checksum mismatch"):
        load_model(model_path)


def test_check3_sklearn_minor_mismatch(tmp_path: Path, monkeypatch) -> None:
    model_path, _ = _copy_model(tmp_path)
    monkeypatch.setattr(sklearn, "__version__", "1.7.2")
    with pytest.raises(ModelLoadError, match="scikit-learn version mismatch"):
        load_model(model_path)


def test_check3_sklearn_patch_difference_warns_only(tmp_path: Path, monkeypatch) -> None:
    model_path, meta_path = _copy_model(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    major, minor, _ = meta["versions"]["sklearn"].split(".")
    monkeypatch.setattr(sklearn, "__version__", f"{major}.{minor}.99")
    with pytest.warns(RuntimeWarning, match="patch version differs"):
        assert load_model(model_path).threshold > 0


def test_check4_not_a_pickle(tmp_path: Path) -> None:
    model_path, meta_path = _copy_model(tmp_path)
    model_path.write_bytes(b"this is not a pickle")
    _patch_meta(meta_path, artifact_sha256=_sha(model_path))
    with pytest.raises(ModelLoadError, match="could not be unpickled"):
        load_model(model_path)


def test_check4_no_predict_proba(tmp_path: Path) -> None:
    model_path, meta_path = _copy_model(tmp_path)
    joblib.dump({"not": "a model"}, model_path)
    _patch_meta(meta_path, artifact_sha256=_sha(model_path))
    with pytest.raises(ModelLoadError, match="has no predict_proba"):
        load_model(model_path)


def test_check5_feature_columns(tmp_path: Path) -> None:
    model_path, meta_path = _copy_model(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    _patch_meta(meta_path, feature_columns=meta["feature_columns"][:-1])
    with pytest.raises(ModelLoadError, match="feature columns differ"):
        load_model(model_path)


@pytest.mark.parametrize("bad", [0.0, 1.0, 1.5, None, "0.3", float("nan")])
def test_check6_threshold(tmp_path: Path, bad: object) -> None:
    model_path, meta_path = _copy_model(tmp_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["threshold"] = bad
    meta_path.write_text(json.dumps(meta), encoding="utf-8")  # NaN is written as NaN
    with pytest.raises(ModelLoadError, match="threshold"):
        load_model(model_path)


def test_canary_record_is_clean() -> None:
    assert set(CANARY_RECORD) == set(features.schema.RAW_COLUMNS)
    assert features.featurize_record(CANARY_RECORD).issues == ()


# ---------------------------------------------------------------------------- score_frame


def test_score_frame_stream_counts(stream_scores: pd.DataFrame) -> None:
    s = stream_scores
    assert list(s.columns) == list(SCORED_COLUMNS)
    assert len(s) == 4430 and s["session_id"].is_unique
    assert int(s["is_flagged"].sum()) == 249
    assert s["latency_ms"].isna().all()


def test_score_frame_degraded_rows(stream_scores: pd.DataFrame) -> None:
    s = stream_scores
    degraded = s[s["status"] == "degraded"]
    assert set(degraded["session_id"]) == set(DEGRADED)
    for sid, issues in zip(degraded["session_id"], degraded["issues"], strict=True):
        errors = [c for c in issues.split(";") if features.is_error(c)]
        assert errors == [DEGRADED[sid]], sid
        assert set(issues.split(";")) <= {DEGRADED[sid], "missing:battery_level"}
    ok = s[s["status"] == "ok"]
    assert all(not any(features.is_error(c) for c in i.split(";") if c) for i in ok["issues"])


def test_score_frame_needs_review(stream_scores: pd.DataFrame) -> None:
    s = stream_scores
    assert set(s.loc[s["needs_review"] == 1, "session_id"]) == NEEDS_REVIEW


def test_score_frame_matches_pipeline(model: LoadedModel) -> None:
    raw = features.load_raw_csv(config.STREAM_CSV).head(50)
    s = score_frame(model, raw)
    proba = model.pipeline.predict_proba(raw)[:, 1]
    assert (s["risk_score"].to_numpy() == proba).all()
    assert (s["is_flagged"].to_numpy() == (proba >= model.threshold)).all()


def test_needs_review_rule() -> None:
    assert needs_review(0, ("bad_numeric:handshake_ms",)) == 1
    assert needs_review(0, ("bad_sensor_reading",)) == 1
    assert needs_review(0, ("internal_error:sensor_payload",)) == 1
    assert needs_review(1, ("bad_numeric:handshake_ms",)) == 0  # already flagged
    assert needs_review(0, ("missing:sensor_consistency",)) == 0  # info level, expected
    assert needs_review(0, ("missing:sensor_consistency_x",)) == 0
    assert needs_review(0, ("missing:event_ts",)) == 0
    assert needs_review(0, ()) == 0


def test_written_scores_round_trip(stream_scores: pd.DataFrame) -> None:
    buf = io.StringIO()
    write_scored_rows(buf, stream_scores.head(200), header=True)
    # Parse the score text with Python's float(): it round-trips repr() exactly. pandas' own
    # float parser does not on every version, and float_precision= is deprecated in pandas 3.
    back = pd.read_csv(io.StringIO(buf.getvalue()), keep_default_na=False, dtype=str)
    assert list(back.columns) == list(SCORED_COLUMNS)
    scores = back["risk_score"].map(float).to_numpy()
    assert (scores == stream_scores["risk_score"].head(200).to_numpy()).all()
    assert (back["latency_ms"] == "").all()


def test_raw_row() -> None:
    row = raw_row({"session_id": "s1", "handshake_ms": 12.5, "retry_count": None, "x": 1})
    assert list(row) == list(features.schema.RAW_COLUMNS)
    assert row["session_id"] == "s1" and row["handshake_ms"] == "12.5"
    assert row["retry_count"] == "" and row["event_ts"] == ""
    assert json.loads(raw_row({"sensor_payload": {"a": 1}})["sensor_payload"]) == {"a": 1}
