"""Model pipelines: raw DataFrame (strings from ``load_raw_csv``) -> probability.

Every pipeline starts with ``RawFeaturizer``, so the fitted artifact maps a raw record
straight to a score and the stream has nothing to re-implement. Everything learned from
data (imputation medians, scaling, one-hot vocabularies, model weights) sits after the
featurizer, so it is fitted inside each CV fold.

No hyperparameter was tuned: every value below was fixed before evaluation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from vigil.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    HOD_FEATURES,
    LOG_FEATURES,
    NUMERIC_FEATURES,
    PERMISSION_FEATURES,
    SENSOR_FEATURES,
    TS_FEATURES,
    UA_NUMERIC_FEATURES,
    build_features,
)

NOISE_COLUMNS: tuple[str, ...] = ("noise_a", "noise_b", "noise_c")

# Feature groups that ablations can drop, keyed by the raw column they come from.
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "sensor_payload": SENSOR_FEATURES,
    "event_ts": TS_FEATURES,
    "granted_permissions": PERMISSION_FEATURES,
    "client_ua": (*UA_NUMERIC_FEATURES, "ua_format", "ua_major_cat"),
    "hour_of_day": HOD_FEATURES,
}

# The four heavy-tailed columns and their log copies (see features.LOG_FEATURES).
SKEWED_RAW: tuple[str, ...] = (
    "handshake_ms",
    "session_duration_s",
    "scan_duration_ms",
    "step_ratio",
)
SKEWED_LOG: tuple[str, ...] = LOG_FEATURES

MODEL_KINDS: tuple[str, ...] = ("rule", "lr", "hgb")

# Amendment 1 (2026-12-07, see reports/model_report.md): a feature that is constant within
# every training account while varying across accounts can only identify accounts, and
# evaluation is grouped by account, so it is not a model input. In both files every account
# reports exactly one app version, so the UA version features qualify. The UA is still
# parsed (ua_format stays an input; the consistency issues are still raised).
# train.py re-derives this list from the data and fails if it no longer matches.
MODEL_EXCLUDED_FEATURES: tuple[str, ...] = (
    "ua_major",
    "ua_minor",
    "ua_patch",
    "ua_version_num",
    "ua_major_cat",
)


def account_constant_features(features: pd.DataFrame, groups: pd.Series) -> list[str]:
    """Features constant within every group (account) but varying across groups.

    NaN counts as a value (``dropna=False``), so "always missing in this account" is constant
    too. A feature constant overall (e.g. always 0) is not selected: it identifies nothing.
    """
    keys = np.asarray(groups)
    within = features.groupby(keys, sort=False).nunique(dropna=False)
    constant_within = (within == 1).all()
    varies = features.nunique(dropna=False) > 1
    return [c for c in features.columns if constant_within[c] and varies[c]]


class RawFeaturizer(BaseEstimator, TransformerMixin):
    """Raw sessions DataFrame -> feature frame via ``features.build_features``.

    Stateless: ``fit`` learns nothing, so fitting it inside or outside a CV fold is the same.

    Parameters
    ----------
    include_noise : append any of ``noise_a/b/c`` (numeric, coerced). True means all three;
        a tuple of names selects a subset. Used only for the noise ablation.
    exclude_groups : names from ``FEATURE_GROUPS`` whose features are dropped (ablations).
    exclude_features : individual features dropped after ``exclude_groups`` (before noise).
        Defaults to ``MODEL_EXCLUDED_FEATURES`` (Amendment 1); ``()`` keeps them (ablation).
    """

    def __init__(
        self,
        include_noise: bool | tuple[str, ...] = False,
        exclude_groups: tuple[str, ...] = (),
        exclude_features: tuple[str, ...] = MODEL_EXCLUDED_FEATURES,
    ) -> None:
        self.include_noise = include_noise
        self.exclude_groups = exclude_groups
        self.exclude_features = exclude_features

    # -- column bookkeeping (pure functions of the parameters) ------------------------

    def _noise_columns(self) -> tuple[str, ...]:
        if self.include_noise is True:
            return NOISE_COLUMNS
        if not self.include_noise:
            return ()
        return tuple(c for c in NOISE_COLUMNS if c in self.include_noise)

    def _dropped(self) -> set[str]:
        unknown = set(self.exclude_groups) - set(FEATURE_GROUPS)
        if unknown:
            raise ValueError(f"unknown feature groups: {sorted(unknown)}")
        dropped = {c for g in self.exclude_groups for c in FEATURE_GROUPS[g]}
        # getattr: a v1.0 artifact was pickled before this parameter existed and excluded
        # nothing, so () reproduces its behaviour exactly.
        features = tuple(getattr(self, "exclude_features", ()))
        unknown_features = set(features) - set(FEATURE_COLUMNS)
        if unknown_features:
            raise ValueError(f"unknown features: {sorted(unknown_features)}")
        return dropped | set(features)

    def numeric_columns(self) -> list[str]:
        dropped = self._dropped()
        return [c for c in NUMERIC_FEATURES if c not in dropped] + list(self._noise_columns())

    def categorical_columns(self) -> list[str]:
        dropped = self._dropped()
        return [c for c in CATEGORICAL_FEATURES if c not in dropped]

    def output_columns(self) -> list[str]:
        dropped = self._dropped()
        kept = [c for c in FEATURE_COLUMNS if c not in dropped]
        return kept + list(self._noise_columns())

    # -- sklearn API ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame, y: Any = None) -> RawFeaturizer:
        self.feature_names_out_ = np.asarray(self.output_columns(), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.select(full_feature_frame(X))

    def select(self, full: pd.DataFrame) -> pd.DataFrame:
        """Pick this configuration's columns from a ``full_feature_frame`` (cached path)."""
        return full[self.output_columns()]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.output_columns(), dtype=object)


def full_feature_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """All features plus the three noise columns. Featurize once, then ``select`` per config."""
    feats, _ = build_features(raw)
    for col in NOISE_COLUMNS:
        values = raw[col] if col in raw.columns else pd.Series(np.nan, index=raw.index)
        feats[col] = pd.to_numeric(values, errors="coerce").astype("float64")
    return feats


class RuleBaseline(ClassifierMixin, BaseEstimator):
    """Fixed rule, decided before evaluation; nothing is fitted.

    Flag if sensor_consistency < 0.5 OR handshake_ms > 150. The cut-offs are round numbers
    between the class medians (consistency 0.86 vs 0.18; handshake 58 vs 221 ms).
    Missing values never trigger the rule (NaN comparisons are False).
    """

    def __init__(self, consistency_below: float = 0.5, handshake_above: float = 150.0) -> None:
        self.consistency_below = consistency_below
        self.handshake_above = handshake_above

    def fit(self, X: pd.DataFrame, y: Any = None) -> RuleBaseline:
        self.classes_ = np.array([0, 1])
        return self

    def _flag(self, X: pd.DataFrame) -> np.ndarray:
        consistency = pd.to_numeric(X["sensor_consistency"], errors="coerce").to_numpy(float)
        handshake = pd.to_numeric(X["handshake_ms"], errors="coerce").to_numpy(float)
        with np.errstate(invalid="ignore"):
            return (consistency < self.consistency_below) | (handshake > self.handshake_above)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self._flag(X).astype(float)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._flag(X).astype(int)


def _one_hot() -> OneHotEncoder:
    # Categories never seen in training (e.g. "other") encode as all zeros instead of failing.
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def build_pipeline(
    kind: str,
    include_noise: bool | tuple[str, ...] = False,
    exclude_groups: tuple[str, ...] = (),
    exclude_features: tuple[str, ...] = MODEL_EXCLUDED_FEATURES,
) -> Pipeline:
    """Unfitted pipeline ``featurize -> [prep ->] clf`` for kind in ``MODEL_KINDS``."""
    featurizer = RawFeaturizer(
        include_noise=include_noise,
        exclude_groups=tuple(exclude_groups),
        exclude_features=tuple(exclude_features),
    )
    numeric = featurizer.numeric_columns()
    categorical = featurizer.categorical_columns()

    if kind == "rule":
        return Pipeline([("featurize", featurizer), ("clf", RuleBaseline())])

    if kind == "lr":
        # Linear model + heavy right tails (handshake median 58 vs max 917 ms): use the log
        # copies INSTEAD of the raw columns.
        numeric = [c for c in numeric if c not in SKEWED_RAW]
        prep = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [
                            # Median learned per fold; the indicator keeps "was missing" as signal.
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    numeric,
                ),
                ("cat", _one_hot(), categorical),
            ],
            remainder="drop",
        )
        clf = LogisticRegression(
            # Plain L2. sklearn 1.8+ deprecates penalty="l2"; l1_ratio=0.0 is the same model.
            l1_ratio=0.0,
            # Default strength: ~70 features on ~12k rows needs no tuning, and we do not tune.
            C=1.0,
            # Unweighted keeps scores close to probabilities; imbalance is handled by the
            # FPR-based threshold instead.
            class_weight=None,
            solver="lbfgs",
            max_iter=2000,  # enough to converge on standardised inputs
        )
        return Pipeline([("featurize", featurizer), ("prep", prep), ("clf", clf)])

    if kind == "hgb":
        # Trees are invariant to monotonic transforms, so use the raw columns, not the logs.
        numeric = [c for c in numeric if c not in SKEWED_LOG]
        prep = ColumnTransformer(
            [
                ("num", "passthrough", numeric),  # HGB handles NaN natively
                ("cat", _one_hot(), categorical),
            ],
            remainder="drop",
        )
        clf = HistGradientBoostingClassifier(
            learning_rate=0.05,  # modest capacity: small steps ...
            max_iter=300,  # ... a fixed number of them ...
            max_leaf_nodes=15,  # ... and small trees
            # Every leaf must cover >= 100 sessions, so a tree cannot carve out one account's
            # fingerprint (only ~6 heavy positive accounts exist).
            min_samples_leaf=100,
            l2_regularization=1.0,
            early_stopping=False,  # identical, reproducible fits per fold (no inner split)
            random_state=42,
        )
        return Pipeline([("featurize", featurizer), ("prep", prep), ("clf", clf)])

    raise ValueError(f"unknown model kind {kind!r}; expected one of {MODEL_KINDS}")


def post_featurizer(pipeline: Pipeline) -> Pipeline:
    """The part after ``featurize`` (for the cached-feature evaluation path). Shares steps."""
    return Pipeline(pipeline.steps[1:])
