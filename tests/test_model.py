"""Tests for the model pipelines, metric helpers and the committed artifact."""

from __future__ import annotations

import json
import math

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from vigil import config, features
from vigil.evaluation import point_at_threshold, threshold_at_fpr
from vigil.model import (
    FEATURE_GROUPS,
    MODEL_EXCLUDED_FEATURES,
    RawFeaturizer,
    RuleBaseline,
    account_constant_features,
    build_pipeline,
    full_feature_frame,
    post_featurizer,
)
from vigil.train import META_PATH, MODEL_PATH, sha256_file, sign_stability

META_KEYS = {
    "model_version",
    "selected_model",
    "shipped",
    "threshold",
    "threshold_rule",
    "feature_columns",
    "numeric_features",
    "categorical_features",
    "versions",
    "train_data_sha256",
    "git_commit",
    "created_at",
    "metrics_summary",
    "amendments",
    "artifact_sha256",
}
MODEL_COLUMNS = [c for c in features.FEATURE_COLUMNS if c not in MODEL_EXCLUDED_FEATURES]


@pytest.fixture(scope="module")
def train_df() -> pd.DataFrame:
    return features.load_raw_csv(config.TRAIN_CSV)


@pytest.fixture(scope="module")
def stream_df() -> pd.DataFrame:
    return features.load_raw_csv(config.STREAM_CSV)


@pytest.fixture(scope="module")
def small_train(train_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    y = train_df["label"].astype(int).to_numpy()
    sub, _, y_sub, _ = train_test_split(train_df, y, train_size=2000, stratify=y, random_state=0)
    return sub, y_sub


# ------------------------------------------------------------------------ featurizer


def test_featurizer_is_stateless(train_df: pd.DataFrame) -> None:
    a, b = train_df.iloc[:300], train_df.iloc[300:600]
    from_a = RawFeaturizer().fit(a).transform(b)
    from_b = RawFeaturizer().fit(b).transform(b)
    pd.testing.assert_frame_equal(from_a, from_b)


def test_featurizer_default_columns(train_df: pd.DataFrame) -> None:
    fz = RawFeaturizer().fit(train_df.iloc[:5])
    assert list(fz.get_feature_names_out()) == MODEL_COLUMNS
    assert list(fz.transform(train_df.iloc[:5]).columns) == MODEL_COLUMNS
    everything = RawFeaturizer(exclude_features=()).transform(train_df.iloc[:5])
    assert list(everything.columns) == features.FEATURE_COLUMNS


def test_default_pipeline_drops_ua_version_but_record_keeps_it(train_df: pd.DataFrame) -> None:
    # Amendment 1: the version is still parsed per record, it is just not a model input.
    out = build_pipeline("lr").steps[0][1].transform(train_df.iloc[:5])
    assert not set(MODEL_EXCLUDED_FEATURES) & set(out.columns)
    assert "ua_format" in out.columns
    rec = features.featurize_record(train_df.iloc[0].to_dict())
    assert set(MODEL_EXCLUDED_FEATURES) <= set(rec.features)
    assert rec.features["ua_major"] == 4


def test_account_constant_features() -> None:
    frame = pd.DataFrame(
        {
            "per_account": [1.0, 1.0, 2.0, 2.0, 3.0],  # constant within, varies across -> yes
            "everywhere": [0.0, 0.0, 0.0, 0.0, 0.0],  # constant overall -> no
            "varies_within": [1.0, 2.0, 2.0, 2.0, 3.0],  # not constant in account a -> no
            "nan_per_account": [np.nan, np.nan, 5.0, 5.0, 5.0],  # NaN is a value -> yes
            "nan_mixed": [np.nan, 1.0, 5.0, 5.0, 5.0],  # NaN vs 1.0 in account a -> no
            "cat": ["x", "x", "y", "y", "y"],  # works for strings -> yes
        }
    )
    groups = pd.Series(["a", "a", "b", "b", "c"], index=[10, 11, 12, 13, 14])  # index ignored
    assert account_constant_features(frame, groups) == ["per_account", "nan_per_account", "cat"]


def test_excluded_features_match_training_data(train_df: pd.DataFrame) -> None:
    feats, _ = features.build_features(train_df)
    found = account_constant_features(feats, train_df["account_id"])
    assert set(found) == set(MODEL_EXCLUDED_FEATURES)


def test_featurizer_options(train_df: pd.DataFrame) -> None:
    out = RawFeaturizer(include_noise=True, exclude_groups=("sensor_payload",)).transform(
        train_df.iloc[:5]
    )
    assert not set(FEATURE_GROUPS["sensor_payload"]) & set(out.columns)
    assert list(out.columns[-3:]) == ["noise_a", "noise_b", "noise_c"]
    assert out["noise_a"].dtype == "float64"
    single = RawFeaturizer(include_noise=("noise_b",)).transform(train_df.iloc[:5])
    assert list(single.columns) == [*MODEL_COLUMNS, "noise_b"]
    with pytest.raises(ValueError):
        RawFeaturizer(exclude_groups=("nope",)).output_columns()


# ------------------------------------------------------------------------- pipelines


def test_lr_scores_whole_stream(
    small_train: tuple[pd.DataFrame, np.ndarray], stream_df: pd.DataFrame
) -> None:
    X, y = small_train
    pipe = build_pipeline("lr").fit(X, y)
    s = pipe.predict_proba(stream_df)[:, 1]
    assert s.shape == (4430,)
    assert np.all(np.isfinite(s)) and np.all((s >= 0) & (s <= 1))


@pytest.mark.parametrize("kind", ["lr", "hgb", "rule"])
def test_cached_path_equals_raw_pipeline(
    kind: str, small_train: tuple[pd.DataFrame, np.ndarray], train_df: pd.DataFrame
) -> None:
    X, y = small_train
    sample = train_df.sample(n=300, random_state=1)
    raw_scores = build_pipeline(kind).fit(X, y).predict_proba(sample)[:, 1]

    pipe = build_pipeline(kind)
    fz = pipe.steps[0][1]
    post = post_featurizer(pipe).fit(fz.select(full_feature_frame(X)), y)
    cached_scores = post.predict_proba(fz.select(full_feature_frame(sample)))[:, 1]
    np.testing.assert_array_equal(raw_scores, cached_scores)


def test_rule_baseline_ignores_missing() -> None:
    clf = RuleBaseline().fit(None)
    X = pd.DataFrame(
        {
            "sensor_consistency": [np.nan, 0.4, 0.9, 0.9, np.nan],
            "handshake_ms": [np.nan, 50.0, 151.0, 100.0, 200.0],
        }
    )
    assert clf.predict_proba(X)[:, 1].tolist() == [0.0, 1.0, 1.0, 0.0, 1.0]


def test_unknown_kind() -> None:
    with pytest.raises(ValueError):
        build_pipeline("svm")


# -------------------------------------------------------------------------- artifact


def test_committed_model_round_trip(train_df: pd.DataFrame, tmp_path) -> None:
    model = joblib.load(MODEL_PATH)
    head = train_df.iloc[:500]
    s1 = model.predict_proba(head)[:, 1]
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    s2 = joblib.load(path).predict_proba(head)[:, 1]
    np.testing.assert_array_equal(s1, s2)
    assert np.all((s1 >= 0) & (s1 <= 1))


def test_model_meta() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    assert META_KEYS <= set(meta)
    assert 0 < meta["threshold"] < 1
    assert meta["shipped"] in ("final", "dev")
    assert meta["feature_columns"] == MODEL_COLUMNS
    assert meta["numeric_features"] == [c for c in MODEL_COLUMNS if c in features.NUMERIC_FEATURES]
    assert meta["categorical_features"] == [
        c for c in MODEL_COLUMNS if c in features.CATEGORICAL_FEATURES
    ]
    assert [a["id"] for a in meta["amendments"]] == ["A1"]  # the ship rule is not an amendment
    assert meta["amendments"][0]["excluded"] == list(MODEL_EXCLUDED_FEATURES)
    assert meta["artifact_sha256"] == sha256_file(MODEL_PATH)
    assert meta["train_data_sha256"] == sha256_file(config.TRAIN_CSV)


def test_model_artifact_is_small() -> None:
    assert MODEL_PATH.stat().st_size < 1_000_000


# --------------------------------------------------------------------- threshold_at_fpr

# Hand-made: 4 positives, 6 negatives, ties at 0.8 and 0.6 (one positive + one negative each).
SCORES = np.array([0.9, 0.8, 0.8, 0.7, 0.6, 0.6, 0.5, 0.4, 0.3, 0.2])
LABELS = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0, 0])


def test_threshold_allows_one_negative() -> None:
    # 1/6 <= 0.2 < 2/6: at most one negative may be flagged. 0.6 would flag two (0.8 and 0.6).
    op = threshold_at_fpr(LABELS, SCORES, max_fpr=0.2)
    assert op.threshold == 0.7
    assert op.n_flagged == 4
    assert op.recall == 0.75 and op.precision == 0.75
    assert op.fpr == pytest.approx(1 / 6)


def test_threshold_tie_with_negative_is_excluded() -> None:
    # FPR 0: the positive at 0.8 is tied with a negative, so t must sit above 0.8.
    op = threshold_at_fpr(LABELS, SCORES, max_fpr=0.0)
    assert op.threshold == 0.9
    assert (op.n_flagged, op.recall, op.fpr) == (1, 0.25, 0.0)


def test_threshold_is_lowest_and_flags_ties_together() -> None:
    op = threshold_at_fpr(LABELS, SCORES, max_fpr=0.5)  # up to 3 negatives
    assert op.threshold == 0.5
    assert point_at_threshold(LABELS, SCORES, op.threshold) == op
    assert op.fpr == 0.5


def test_threshold_all_negative() -> None:
    y = np.zeros(10, dtype=int)
    s = np.linspace(0.05, 0.95, 10)
    op = threshold_at_fpr(y, s, max_fpr=0.1)
    assert op.threshold == pytest.approx(0.95)
    assert math.isnan(op.recall)
    assert op.fpr == pytest.approx(0.1)
    assert op.precision == 0.0


def test_threshold_unreachable_flags_nothing() -> None:
    y = np.array([0, 1, 0, 1])
    s = np.full(4, 0.5)  # all tied: any observed threshold flags every negative
    op = threshold_at_fpr(y, s, max_fpr=0.01)
    assert op.threshold > 0.5
    assert op.n_flagged == 0 and op.recall == 0.0 and math.isnan(op.precision)


def test_threshold_all_positive() -> None:
    op = threshold_at_fpr(np.ones(3), np.array([0.1, 0.5, 0.9]))
    assert op.threshold == 0.1 and op.recall == 1.0 and math.isnan(op.fpr)


# ------------------------------------------------------------- ship rule: gate G5


def _fold_coefs(n_folds: int = 15, flip: dict[str, int] | None = None) -> list[dict[str, float]]:
    """Fold models matching FINAL_COEF, with ``flip[name]`` of them sign-flipped."""
    flip = flip or {}
    folds = []
    for k in range(n_folds):
        fold = {n: (-c if k < flip.get(n, 0) else c) for n, c in FINAL_COEF.items()}
        folds.append(fold)
    return folds


# 12 numeric features (|coef| order: f0..f8, missingindicator_x, f9, small) plus a one-hot
# level that is the largest coefficient overall. The numeric top 10 is f0..f8 + the indicator.
FINAL_COEF: dict[str, float] = {
    "cat__connection_type_ethernet": 3.0,
    **{f"num__f{i}": (-1) ** i * (2.0 - i / 10) for i in range(10)},
    "num__missingindicator_x": 1.15,  # between f8 (1.2) and f9 (1.1): numeric rank 10
    "num__small": 0.01,  # numeric rank 12: outside the top 10
}


def test_g5_ignores_one_hot_flip() -> None:
    folds = _fold_coefs(flip={"cat__connection_type_ethernet": 7})  # agrees in only 8/15
    gate = sign_stability(FINAL_COEF, folds, prefix="num__")
    assert gate["pass"] and gate["min_folds_agree"] == 15
    assert all(n.startswith("num__") for n in gate["value"])
    # The all-features diagnostic does see the flip.
    diagnostic = sign_stability(FINAL_COEF, folds)
    assert not diagnostic["pass"] and diagnostic["min_folds_agree"] == 8


def test_g5_fails_on_numeric_flip_in_top10() -> None:
    gate = sign_stability(FINAL_COEF, _fold_coefs(flip={"num__f3": 2}), prefix="num__")
    assert gate["min_folds_agree"] == 13 and not gate["pass"]
    gate = sign_stability(FINAL_COEF, _fold_coefs(flip={"num__missingindicator_x": 2}), "num__")
    assert not gate["pass"]  # missing indicators are part of the numeric branch


def test_g5_one_flip_tolerated_and_outside_top10_ignored() -> None:
    assert sign_stability(FINAL_COEF, _fold_coefs(flip={"num__f0": 1}), prefix="num__")["pass"]
    gate = sign_stability(FINAL_COEF, _fold_coefs(flip={"num__small": 15}), prefix="num__")
    assert gate["pass"] and "num__small" not in gate["value"]


def test_g5_missing_feature_counts_as_disagreement() -> None:
    folds = _fold_coefs()
    for fold in folds[:2]:
        del fold["num__f1"]
    assert not sign_stability(FINAL_COEF, folds, prefix="num__")["pass"]
