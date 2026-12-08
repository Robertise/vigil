"""Train, evaluate and ship the model. Run with ``python -m vigil.train`` (or ``make train``).

Pre-registered protocol, run in this order (see README "Evaluation details"):

2.0 account-constant check: Amendment 1 (added 2026-12-07 after the v1.0 run)
2.1 lockbox: ~20% of accounts held out, untouched until 2.8
2.2 repeated grouped CV on dev: 5 folds x seeds (1, 2, 3) = 15 folds, candidates rule/lr/hgb
2.3 metrics per fold and on each seed's pooled out-of-fold (OOF) scores
2.4 selection rule (LR unless HGB is clearly and consistently better)
2.5 threshold: lowest score with OOF FPR <= 1%, median over the 3 seeds
2.6 ablations (feature groups, noise columns, rows with missing sensor_consistency)
2.7 robustness: account bootstrap CI, learning curve, temporal check, random-split contrast
2.8 lockbox evaluation (once)
2.9 final refit on all rows; ship it unless a behaviour gate (G1-G5) fails, else the dev model

Speed: the featurizer is stateless, so features are computed once and the post-featurizer
part of each pipeline is fitted on the cached frame (exactly equivalent; tested). The
shipped models are fitted end to end on the raw DataFrame.

Outputs: models/model.joblib, models/model_meta.json, reports/metrics.json,
reports/model_report.md. Every random step uses a fixed seed, so reruns give identical
metrics apart from ``created_at``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from vigil import config
from vigil.evaluation import mean_std, point_at_threshold, score_metrics, threshold_at_fpr
from vigil.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    load_raw_csv,
)
from vigil.model import (
    FEATURE_GROUPS,
    MODEL_EXCLUDED_FEATURES,
    NOISE_COLUMNS,
    account_constant_features,
    build_pipeline,
    full_feature_frame,
    post_featurizer,
)

MODELS_DIR: Path = config.PROJECT_ROOT / "models"
REPORTS_DIR: Path = config.PROJECT_ROOT / "reports"
MODEL_PATH: Path = MODELS_DIR / "model.joblib"
META_PATH: Path = MODELS_DIR / "model_meta.json"
METRICS_PATH: Path = REPORTS_DIR / "metrics.json"
REPORT_PATH: Path = REPORTS_DIR / "model_report.md"

MODEL_VERSION = "1.1.0"
THRESHOLD_RULE = "lowest score with OOF FPR <= 1%, median of 3 seeds"

# Pre-registered constants. Changing any of these changes the experiment.
LOCKBOX_SEED = 0
CV_SEEDS = (1, 2, 3)
N_SPLITS = 5
MAX_FPR = 0.01
HEAVY_RATE = 0.5
SELECT_MIN_GAIN = 0.02
SELECT_MIN_WINS = 12
NOISE_MIN_GAIN = 0.01
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 7
LC_FRACTIONS = (0.5, 0.75, 1.0)
LC_SEED = 11
TEMPORAL_CUTOFF = pd.Timestamp("2026-10-01", tz="UTC")
RANDOM_SPLIT_SEED = 1
CHECK_SIGN_MIN_FOLDS = 14
CHECK_TOP_COEFS = 10
CHECK_MIN_SPEARMAN = 0.95
CHECK_MAX_INSAMPLE_FPR = 0.015
CHECK_MAX_FLAG_RATE_DIFF = 0.02
CANDIDATES = ("rule", "lr", "hgb")

# Amendment 1, decided on 2026-12-07 after the v1.0 run (the lockbox had already been opened
# once under v1.0). The rule text is quoted verbatim in the report and in the metadata.
AMENDMENT_1_RULE = (
    "A feature is excluded from the model if, in the training data, it is constant within "
    "every account while varying across accounts. Such a feature can only identify accounts, "
    "and evaluation is grouped by account."
)
AMENDMENT_1_REASON = (
    "Every account reports exactly one app version, so the UA version features identify "
    "accounts: the model learned 'v4/v6 = suspicious' from ~5 heavy accounts and would "
    "transfer that to unrelated stream accounts on the same versions."
)
AMENDMENTS = [
    {
        "id": "A1",
        "date": "2026-12-07",
        "rule": AMENDMENT_1_RULE,
        "excluded": list(MODEL_EXCLUDED_FEATURES),
        "reason": AMENDMENT_1_REASON,
    }
]
# v1.0 lockbox result (first and only clean look at the lockbox), quoted in the report.
V1_0_LOCKBOX_LINE = (
    "The lockbox was first opened under v1.0 (PR-AUC 0.916, recall 0.820 at FPR 0.004). "
    "The v1.1 lockbox number below is a second look and no longer a clean holdout."
)

_T0 = time.perf_counter()


def log(msg: str) -> None:
    # ASCII only: the Windows console's code page cannot print "±".
    msg = msg.replace("±", "+/-")
    print(f"[{time.perf_counter() - _T0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------------ data model


@dataclass
class Data:
    raw: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    full: pd.DataFrame  # cached full_feature_frame(raw)
    dev: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))  # positions
    lockbox: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    folds: list[tuple[int, int, np.ndarray, np.ndarray]] = field(default_factory=list)
    # folds: (seed, fold index, train positions, test positions), positions local to dev

    @property
    def y_dev(self) -> np.ndarray:
        return self.y[self.dev]


@dataclass
class CVResult:
    kind: str
    config: dict[str, Any]
    fold_metrics: list[dict[str, Any]]
    oof: dict[int, np.ndarray]  # seed -> scores over dev (local positions)
    models: list[Pipeline]  # fitted post-featurizer pipelines, one per fold

    def values(self, metric: str) -> np.ndarray:
        return np.array([m[metric] for m in self.fold_metrics], dtype=float)


# ------------------------------------------------------------------------- helpers


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def heavy_accounts(raw: pd.DataFrame, y: np.ndarray) -> set[str]:
    rate = pd.Series(y, index=raw.index).groupby(raw["account_id"]).mean()
    return set(rate.index[rate > HEAVY_RATE])


def fit_score(
    kind: str,
    cfg: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
) -> tuple[np.ndarray, Pipeline]:
    """Fit the post-featurizer pipeline on cached features; return test scores + model."""
    post = clone(post_featurizer(build_pipeline(kind, **cfg)))
    post.fit(X.iloc[train], y[train])
    return post.predict_proba(X.iloc[test])[:, 1], post


def select_features(data: Data, kind: str, cfg: dict[str, Any]) -> pd.DataFrame:
    featurizer = build_pipeline(kind, **cfg).steps[0][1]
    return featurizer.select(data.full)


def run_cv(data: Data, kind: str, cfg: dict[str, Any] | None = None) -> CVResult:
    """Fit and score ``kind`` on the 15 dev folds (cached features)."""
    cfg = cfg or {}
    X_dev = select_features(data, kind, cfg).iloc[data.dev]
    y_dev = data.y_dev
    oof = {seed: np.full(len(data.dev), np.nan) for seed in CV_SEEDS}
    fold_metrics, models = [], []
    for seed, k, train, test in data.folds:
        s, model = fit_score(kind, cfg, X_dev, y_dev, train, test)
        oof[seed][test] = s
        m = {"seed": seed, "fold": k, **score_metrics(y_dev[test], s, MAX_FPR)}
        if kind == "rule":
            m["rule_point"] = point_at_threshold(y_dev[test], s, 0.5).as_dict()
        fold_metrics.append(m)
        models.append(model)
    return CVResult(kind, cfg, fold_metrics, oof, models)


def summarize(res: CVResult) -> dict[str, Any]:
    metrics = ("pr_auc", "roc_auc", "brier", "recall_at_fpr", "precision_at_fpr")
    return {m: mean_std(res.values(m)) for m in metrics}


def pooled(res: CVResult, y_dev: np.ndarray, threshold: float | None = None) -> dict[str, Any]:
    out = {}
    for seed in CV_SEEDS:
        entry: dict[str, Any] = score_metrics(y_dev, res.oof[seed], MAX_FPR)
        if threshold is not None:
            entry["at_shipped_threshold"] = point_at_threshold(
                y_dev, res.oof[seed], threshold
            ).as_dict()
        out[str(seed)] = entry
    return out


def jsonable(obj: Any) -> Any:
    """Plain JSON types; NaN -> null; floats rounded to 6 decimals for stable diffs."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        x = float(obj)
        return None if math.isnan(x) or math.isinf(x) else round(x, 6)
    return obj


# ------------------------------------------------------------------ protocol steps


def _constant_share(feats: pd.DataFrame, groups: np.ndarray) -> dict[str, float]:
    within = feats.groupby(groups, sort=False).nunique(dropna=False)
    return {c: float((within[c] == 1).mean()) for c in feats.columns}


def step_account_constant(data: Data) -> dict[str, Any]:
    """Amendment 1: re-derive the account-constant features and insist they match the code."""
    found = account_constant_features(data.full[FEATURE_COLUMNS], data.raw["account_id"])
    log(f"  account-constant features in training data: {found}")
    if set(found) != set(MODEL_EXCLUDED_FEATURES):
        raise RuntimeError(
            "Amendment 1 check failed: account-constant features in the training data "
            f"{found} differ from MODEL_EXCLUDED_FEATURES {list(MODEL_EXCLUDED_FEATURES)}. "
            "Update model.MODEL_EXCLUDED_FEATURES deliberately (and record why) before training."
        )
    stream = load_raw_csv(config.STREAM_CSV)
    stream_feats, _ = build_features(stream)
    s_groups = stream["account_id"].to_numpy()
    cols = list(MODEL_EXCLUDED_FEATURES)
    train_share = _constant_share(data.full[cols], data.groups)
    stream_share = _constant_share(stream_feats[cols], s_groups)
    per_major = (
        pd.Series(stream_feats["ua_major"].to_numpy(), index=s_groups)
        .groupby(level=0)
        .first()
        .value_counts()
        .sort_index()
    )
    return {
        "found": found,
        "matches_model_excluded_features": True,
        "share_of_accounts_constant": {
            c: {"train": train_share[c], "stream": stream_share[c]} for c in cols
        },
        "train_accounts": int(len(set(data.groups))),
        "stream_accounts": int(len(set(s_groups))),
        "stream_accounts_per_ua_major": {
            ("unparsed" if math.isnan(k) else str(int(k))): int(v) for k, v in per_major.items()
        },
    }


def step_lockbox(data: Data) -> dict[str, Any]:
    heavy = heavy_accounts(data.raw, data.y)
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=LOCKBOX_SEED)
    splits = list(sgkf.split(np.zeros(len(data.y)), data.y, data.groups))
    # Fold 0 unless it lacks a heavy account or a positive; then 1, 2, ...
    usable = [
        i
        for i, (_, lock) in enumerate(splits)
        if set(data.groups[lock]) & heavy and data.y[lock].sum() > 0
    ]
    if not usable:  # pragma: no cover - not the case for this data
        raise RuntimeError("no fold contains a heavy account and a positive")
    idx = usable[0]
    dev, lock = splits[idx]
    lock_accounts = set(data.groups[lock])
    n_heavy = len(lock_accounts & heavy)
    n_pos = int(data.y[lock].sum())
    data.dev, data.lockbox = np.sort(dev), np.sort(lock)
    info = {
        "fold_index_used": idx,
        "heavy_accounts_total": len(heavy),
        "accounts": len(lock_accounts),
        "rows": len(lock),
        "positives": n_pos,
        "heavy_accounts": n_heavy,
        "dev_accounts": len(set(data.groups[dev])),
        "dev_rows": len(dev),
        "dev_positives": int(data.y[dev].sum()),
    }
    log(
        f"lockbox: fold index {idx}; {info['accounts']} accounts, {info['rows']} rows, "
        f"{n_pos} positives, {n_heavy} heavy accounts"
    )
    return info


def make_folds(data: Data) -> None:
    g_dev = data.groups[data.dev]
    for seed in CV_SEEDS:
        sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for k, (train, test) in enumerate(sgkf.split(np.zeros(len(data.dev)), data.y_dev, g_dev)):
            data.folds.append((seed, k, train, test))


def step_select(cv: dict[str, CVResult]) -> dict[str, Any]:
    lr, hgb = cv["lr"].values("pr_auc"), cv["hgb"].values("pr_auc")
    gain = float(np.mean(hgb) - np.mean(lr))
    wins = int(np.sum(hgb > lr))
    selected = "hgb" if (gain >= SELECT_MIN_GAIN and wins >= SELECT_MIN_WINS) else "lr"
    return {
        "rule": (
            f"lr unless hgb mean PR-AUC >= lr + {SELECT_MIN_GAIN} "
            f"and hgb wins >= {SELECT_MIN_WINS} of {len(lr)} folds"
        ),
        "hgb_minus_lr_mean_pr_auc": gain,
        "hgb_wins": wins,
        "lr_wins": int(np.sum(lr > hgb)),
        "n_folds": len(lr),
        "selected": selected,
    }


def step_threshold(res: CVResult, y_dev: np.ndarray) -> dict[str, Any]:
    per_seed = {str(s): threshold_at_fpr(y_dev, res.oof[s], MAX_FPR).as_dict() for s in CV_SEEDS}
    values = [per_seed[str(s)]["threshold"] for s in CV_SEEDS]
    return {
        "rule": THRESHOLD_RULE,
        "per_seed": per_seed,
        "threshold": float(np.median(values)),
        "spread": float(max(values) - min(values)),
    }


def step_ablations(data: Data, selected: str, full_res: CVResult) -> dict[str, Any]:
    configs: dict[str, dict[str, Any]] = {
        f"minus_{g}": {"exclude_groups": (g,)} for g in FEATURE_GROUPS
    }
    configs["plus_noise_all"] = {"include_noise": True}
    for col in NOISE_COLUMNS:
        configs[f"plus_{col}"] = {"include_noise": (col,)}
    # Amendment 1: what the excluded UA version features did (put them back).
    configs["plus_ua_version"] = {"exclude_features": ()}

    base_pr, base_rec = full_res.values("pr_auc"), full_res.values("recall_at_fpr")
    results: dict[str, Any] = {}
    runs: dict[str, CVResult] = {}
    for name, cfg in configs.items():
        res = run_cv(data, selected, cfg)
        runs[name] = res
        d_pr = res.values("pr_auc") - base_pr
        d_rec = res.values("recall_at_fpr") - base_rec
        results[name] = {
            "pr_auc": mean_std(res.values("pr_auc")),
            "delta_pr_auc": mean_std(d_pr),
            "delta_recall_at_fpr": mean_std(d_rec),
            "folds_worse_pr_auc": int(np.sum(d_pr < 0)),
        }
        log(f"  ablation {name:28s} dPR-AUC {np.mean(d_pr):+.4f}  dRecall {np.mean(d_rec):+.4f}")

    noise = {}
    for col in NOISE_COLUMNS:
        gain = results[f"plus_{col}"]["delta_pr_auc"]["mean"]
        noise[col] = {
            "delta_pr_auc": gain,
            "decision": "kept_out" if gain < NOISE_MIN_GAIN else "include",
        }

    # Does the payload carry the signal when sensor_consistency (strongest column) is missing?
    missing = (data.raw["sensor_consistency"].iloc[data.dev] == "").to_numpy()
    y_m = data.y_dev[missing]
    subset: dict[str, Any] = {"rows": int(missing.sum()), "positives": int(y_m.sum())}
    for name, res in (("full", full_res), ("minus_sensor_payload", runs["minus_sensor_payload"])):
        per_seed = {str(s): score_metrics(y_m, res.oof[s][missing], MAX_FPR) for s in CV_SEEDS}
        subset[name] = {
            "per_seed": per_seed,
            "pr_auc_mean": float(np.mean([per_seed[str(s)]["pr_auc"] for s in CV_SEEDS])),
            "roc_auc_mean": float(np.mean([per_seed[str(s)]["roc_auc"] for s in CV_SEEDS])),
        }
    return {"configs": results, "noise_decisions": noise, "missing_sensor_consistency": subset}


def step_bootstrap(data: Data, res: CVResult, threshold: float) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    scores, y_dev = res.oof[CV_SEEDS[0]], data.y_dev
    g_dev = data.groups[data.dev]
    accounts = np.array(sorted(set(g_dev)))
    rows = {a: np.flatnonzero(g_dev == a) for a in accounts}
    pr, rec, skipped = [], [], 0
    for _ in range(BOOTSTRAP_DRAWS):
        draw = rng.choice(accounts, size=len(accounts), replace=True)
        idx = np.concatenate([rows[a] for a in draw])
        yb, sb = y_dev[idx], scores[idx]
        if yb.sum() == 0:
            skipped += 1
            continue
        pr.append(score_metrics(yb, sb)["pr_auc"])
        rec.append(point_at_threshold(yb, sb, threshold).recall)

    def pct(xs: list[float]) -> dict[str, float]:
        p = np.percentile(xs, [2.5, 50, 97.5])
        return {"p2_5": float(p[0]), "p50": float(p[1]), "p97_5": float(p[2])}

    return {
        "draws": BOOTSTRAP_DRAWS,
        "skipped_no_positives": skipped,
        "unit": "dev accounts, seed-1 pooled OOF",
        "pr_auc": pct(pr),
        "recall_at_shipped_threshold": pct(rec),
    }


def step_learning_curve(data: Data, selected: str, heavy: set[str]) -> dict[str, Any]:
    rng = np.random.default_rng(LC_SEED)
    X_dev = select_features(data, selected, {}).iloc[data.dev]
    y_dev, g_dev = data.y_dev, data.groups[data.dev]
    per_fraction: dict[float, list[float]] = {f: [] for f in LC_FRACTIONS}
    for seed, _, train, test in data.folds:
        if seed != CV_SEEDS[0]:
            continue
        train_accounts = sorted(set(g_dev[train]))
        strata = [
            [a for a in train_accounts if a in heavy],
            [a for a in train_accounts if a not in heavy],
        ]
        for f in LC_FRACTIONS:
            if f >= 1.0:
                sub = train
            else:
                chosen: list[str] = []
                for stratum in strata:
                    n = round(f * len(stratum))
                    if stratum and n == 0:
                        n = 1
                    chosen += list(rng.choice(stratum, size=n, replace=False)) if n else []
                sub = train[np.isin(g_dev[train], chosen)]
            s, _ = fit_score(selected, {}, X_dev, y_dev, sub, test)
            per_fraction[f].append(score_metrics(y_dev[test], s)["pr_auc"])
    return {
        "seed": CV_SEEDS[0],
        "pr_auc": {str(f): mean_std(v) for f, v in per_fraction.items()},
    }


def step_temporal(data: Data, selected: str, normal: CVResult) -> dict[str, Any]:
    ts = pd.to_datetime(data.raw["event_ts"].iloc[data.dev], utc=True, format="ISO8601")
    before = (ts < TEMPORAL_CUTOFF).to_numpy()
    X_dev = select_features(data, selected, {}).iloc[data.dev]
    y_dev = data.y_dev
    pr, normal_pr = [], []
    for i, (seed, _, train, test) in enumerate(data.folds):
        if seed != CV_SEEDS[0]:
            continue
        tr, te = train[before[train]], test[~before[test]]
        s, _ = fit_score(selected, {}, X_dev, y_dev, tr, te)
        pr.append(score_metrics(y_dev[te], s)["pr_auc"])
        normal_pr.append(normal.fold_metrics[i]["pr_auc"])
    return {
        "cutoff": TEMPORAL_CUTOFF.isoformat(),
        "seed": CV_SEEDS[0],
        "temporal_pr_auc": mean_std(pr),
        "normal_cv_pr_auc_same_folds": mean_std(normal_pr),
    }


def step_random_split(data: Data, cv: dict[str, CVResult]) -> dict[str, Any]:
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SPLIT_SEED)
    y_dev = data.y_dev
    out = {}
    for kind in ("lr", "hgb"):
        X_dev = select_features(data, kind, {}).iloc[data.dev]
        pr = []
        for train, test in skf.split(np.zeros(len(y_dev)), y_dev):
            s, _ = fit_score(kind, {}, X_dev, y_dev, train, test)
            pr.append(score_metrics(y_dev[test], s)["pr_auc"])
        out[kind] = {
            "random_split_pr_auc": mean_std(pr),
            "grouped_cv_pr_auc": mean_std(cv[kind].values("pr_auc")),
        }
    return out


def step_lockbox_eval(
    data: Data, selected: str, threshold: float
) -> tuple[dict[str, Any], Pipeline]:
    raw_dev, raw_lock = data.raw.iloc[data.dev], data.raw.iloc[data.lockbox]
    y_lock = data.y[data.lockbox]
    dev_model = build_pipeline(selected).fit(raw_dev, data.y_dev)
    s = dev_model.predict_proba(raw_lock)[:, 1]
    rule = build_pipeline("rule").fit(raw_dev, data.y_dev)
    s_rule = rule.predict_proba(raw_lock)[:, 1]
    m = score_metrics(y_lock, s, MAX_FPR)
    return {
        "model": selected,
        "pr_auc": m["pr_auc"],
        "roc_auc": m["roc_auc"],
        "brier": m["brier"],
        "at_shipped_threshold": point_at_threshold(y_lock, s, threshold).as_dict(),
        "rule_baseline": point_at_threshold(y_lock, s_rule, 0.5).as_dict(),
    }, dev_model


def coef_by_name(model: Pipeline) -> dict[str, float]:
    names = model[:-1].get_feature_names_out()
    return dict(zip(names, model[-1].coef_.ravel(), strict=True))


def sign_stability(
    final_coef: dict[str, float],
    fold_coefs: list[dict[str, float]],
    prefix: str | None = None,
    top_n: int = CHECK_TOP_COEFS,
    min_folds: int = CHECK_SIGN_MIN_FOLDS,
) -> dict[str, Any]:
    """Sign agreement between the final model and the fold models for the top-|coef| features.

    ``prefix`` restricts the candidates (``"num__"`` = numeric branch, missing indicators
    included). A feature absent from a fold model counts as disagreeing.
    """
    pool = {n: c for n, c in final_coef.items() if prefix is None or n.startswith(prefix)}
    top = sorted(pool, key=lambda n: -abs(pool[n]))[:top_n]
    agree = {
        n: int(sum(np.sign(fc.get(n, 0.0)) == np.sign(pool[n]) for fc in fold_coefs)) for n in top
    }
    min_agree = min(agree.values()) if agree else len(fold_coefs)
    return {
        "value": {n: {"coef": pool[n], "folds_agree": agree[n]} for n in top},
        "min_folds_agree": min_agree,
        "threshold": min_folds,
        "pass": bool(min_agree >= min_folds),
    }


def _gate(gate_id: str, value: float, op: str, threshold: float, **detail: Any) -> dict[str, Any]:
    passed = value >= threshold if op == ">=" else value <= threshold
    return {
        "id": gate_id,
        "value": value,
        "op": op,
        "threshold": threshold,
        "pass": bool(passed),
        **({"detail": detail} if detail else {}),
    }


def step_final_checks(
    data: Data,
    selected: str,
    threshold: float,
    dev_model: Pipeline,
    lc: dict[str, Any],
    selected_cv: CVResult,
) -> tuple[dict[str, Any], Pipeline]:
    """Ship rule: the final model (refit on all rows) unless a behaviour gate fails.

    Gates G1-G5 decide; diagnostics are reported but never gate. One-hot levels are left
    out of the sign gate (G5): a level concentrated in a few accounts can legitimately change
    sign across account-grouped folds.
    """
    final = build_pipeline(selected).fit(data.raw, data.y)
    gates: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}

    lc_pr = lc["pr_auc"]
    v100, v75 = lc_pr["1.0"]["mean"], lc_pr["0.75"]["mean"]
    gates["learning_curve_100_ge_75"] = _gate("G1", v100, ">=", v75)

    lock = data.raw.iloc[data.lockbox]
    s_dev = pd.Series(dev_model.predict_proba(lock)[:, 1])
    s_fin = pd.Series(final.predict_proba(lock)[:, 1])
    rho = float(s_dev.corr(s_fin, method="spearman"))
    gates["lockbox_spearman_dev_vs_final"] = _gate("G2", rho, ">=", CHECK_MIN_SPEARMAN)

    s_train = final.predict_proba(data.raw)[:, 1]
    fpr = point_at_threshold(data.y, s_train, threshold).fpr
    gates["insample_fpr_at_threshold"] = _gate("G3", fpr, "<=", CHECK_MAX_INSAMPLE_FPR)

    stream = load_raw_csv(config.STREAM_CSV)
    rate_dev = float(np.mean(dev_model.predict_proba(stream)[:, 1] >= threshold))
    rate_fin = float(np.mean(final.predict_proba(stream)[:, 1] >= threshold))
    gates["stream_flag_rate_dev_vs_final"] = _gate(
        "G4",
        abs(rate_fin - rate_dev),
        "<=",
        CHECK_MAX_FLAG_RATE_DIFF,
        dev=rate_dev,
        final=rate_fin,
    )

    if selected == "lr":
        final_coef = coef_by_name(final)
        fold_coefs = [coef_by_name(m) for m in selected_cv.models]
        g5 = sign_stability(final_coef, fold_coefs, prefix="num__")
        gates["numeric_coef_sign_stability"] = _gate(
            "G5",
            g5["min_folds_agree"],
            ">=",
            CHECK_SIGN_MIN_FOLDS,
            top_numeric=g5["value"],
        )
        diagnostics["coef_sign_stability"] = sign_stability(final_coef, fold_coefs)
    else:
        na = "n/a (not a linear model)"
        gates["numeric_coef_sign_stability"] = {"id": "G5", "value": na, "pass": True}
        diagnostics["coef_sign_stability"] = {"value": na, "pass": True}

    failed = [name for name, g in gates.items() if not g["pass"]]
    for name, g in gates.items():
        cmp = f"{g['op']} {g['threshold']}" if "op" in g else ""
        log(f"  gate {g['id']} {name:30s} {'PASS' if g['pass'] else 'FAIL'}  {g['value']} {cmp}")
    for name, d in diagnostics.items():
        v = d.get("min_folds_agree", d["value"])
        log(f"  diagnostic {name:27s} {'ok  ' if d['pass'] else 'low '}  {v} (never gates)")
    shipped = "final" if not failed else "dev"
    return {
        "gates": gates,
        "diagnostics": diagnostics,
        "shipped": shipped,
        "failed_gates": failed,
    }, final


# --------------------------------------------------------------------------- report


def _f(x: Any, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _ms(d: dict[str, float], digits: int = 3) -> str:
    return f"{_f(d['mean'], digits)} ± {_f(d['std'], digits)}"


def _table(title: str | None, headers: list[str], rows: list[list[Any]]) -> str:
    lines = [f"### {title}", ""] if title else []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    lines += ["| " + " | ".join(_f(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def render_amendment_1(m: dict[str, Any]) -> str:
    a1 = m["amendments"][0]
    ac = m["account_constant_check"]
    lines = [
        "## Amendment 1",
        "",
        f"Decided {a1['date']} after the v1.0 run. Rule (verbatim):",
        "",
        f"> {a1['rule']}",
        "",
        f"Excluded: {', '.join(f'`{c}`' for c in a1['excluded'])}. {a1['reason']}",
        "",
        f"**{V1_0_LOCKBOX_LINE}**",
        "",
    ]
    share = ac["share_of_accounts_constant"]
    lines.append(
        _table(
            f"Share of accounts where the feature is constant (train {ac['train_accounts']} "
            f"accounts, stream {ac['stream_accounts']})",
            ["feature", "train", "stream"],
            [[c, _f(v["train"]), _f(v["stream"])] for c, v in share.items()],
        )
    )
    per_major = ac["stream_accounts_per_ua_major"]
    lines.append(
        _table(
            "Stream accounts per ua_major",
            ["ua_major", "accounts"],
            [[k, v] for k, v in per_major.items()],
        )
    )
    return "\n".join(lines)


def render_report(m: dict[str, Any]) -> str:
    out = [
        "# Model report",
        "",
        f"Generated by `make train` (`python -m vigil.train`). Machine-readable: "
        f"`reports/metrics.json`. Model version {MODEL_VERSION}.",
        "",
    ]
    out.append(render_amendment_1(m))
    lb = m["lockbox_split"]
    out.append(
        "The evaluation protocol is in the README, section Evaluation details.\n\n"
        + _table(
            "Lockbox split (held-out accounts)",
            [
                "fold index",
                "accounts",
                "rows",
                "positives",
                "heavy accounts",
                "dev accounts",
                "dev rows",
                "dev positives",
            ],
            [
                [
                    lb["fold_index_used"],
                    lb["accounts"],
                    lb["rows"],
                    lb["positives"],
                    lb["heavy_accounts"],
                    lb["dev_accounts"],
                    lb["dev_rows"],
                    lb["dev_positives"],
                ]
            ],
        )
    )
    rows = []
    for kind in CANDIDATES:
        s = m["cv"][kind]["summary"]
        rows.append(
            [
                kind,
                _ms(s["pr_auc"]),
                _ms(s["roc_auc"]),
                _ms(s["brier"], 4),
                _ms(s["recall_at_fpr"]),
                _ms(s["precision_at_fpr"]),
            ]
        )
    out.append(
        _table(
            "Grouped CV on dev (15 folds = 5 folds x seeds 1-3), mean ± std; operating point fitted"
            " per fold at FPR <= 1%",
            ["model", "PR-AUC", "ROC-AUC", "Brier", "recall@1%FPR", "precision@1%FPR"],
            rows,
        )
    )
    rp = [f["rule_point"] for f in m["cv"]["rule"]["folds"]]
    out.append(
        _table(
            "Rule baseline at its fixed rule (sensor_consistency < 0.5 OR handshake_ms > 150), mean"
            " over 15 folds",
            ["recall", "precision", "FPR"],
            [
                [
                    _f(float(np.nanmean([r["recall"] for r in rp]))),
                    _f(float(np.nanmean([r["precision"] for r in rp]))),
                    _f(float(np.nanmean([r["fpr"] for r in rp]))),
                ]
            ],
        )
    )
    rows = []
    for kind in CANDIDATES:
        for seed, p in m["cv"][kind]["pooled_oof"].items():
            rows.append(
                [
                    kind,
                    seed,
                    p["pr_auc"],
                    p["roc_auc"],
                    _f(p["brier"], 4),
                    p["recall_at_fpr"],
                    p["precision_at_fpr"],
                ]
            )
    out.append(
        _table(
            "Pooled OOF per seed",
            ["model", "seed", "PR-AUC", "ROC-AUC", "Brier", "recall@1%FPR", "precision@1%FPR"],
            rows,
        )
    )
    sel = m["selection"]
    out.append(
        _table(
            f"Selection ({sel['rule']})",
            ["hgb − lr mean PR-AUC", "hgb wins", "lr wins", "selected"],
            [
                [
                    _f(sel["hgb_minus_lr_mean_pr_auc"], 4),
                    f"{sel['hgb_wins']}/{sel['n_folds']}",
                    f"{sel['lr_wins']}/{sel['n_folds']}",
                    sel["selected"],
                ]
            ],
        )
    )
    th = m["threshold"]
    rows = [
        [seed, _f(p["threshold"], 4), p["recall"], p["precision"], _f(p["fpr"], 4)]
        for seed, p in th["per_seed"].items()
    ]
    rows.append(
        ["**shipped (median)**", _f(th["threshold"], 4), "", "", f"spread {_f(th['spread'], 4)}"]
    )
    out.append(
        _table(
            f"Threshold ({th['rule']})",
            ["seed", "threshold", "OOF recall", "OOF precision", "OOF FPR"],
            rows,
        )
    )
    rows = []
    for seed, p in m["cv"][sel["selected"]]["pooled_oof"].items():
        a = p["at_shipped_threshold"]
        rows.append([seed, a["recall"], a["precision"], _f(a["fpr"], 4), a["n_flagged"]])
    out.append(
        _table(
            "Selected model's pooled OOF at the shipped threshold",
            ["seed", "recall", "precision", "FPR", "flagged"],
            rows,
        )
    )
    ab = m["ablations"]
    rows = [
        [
            name,
            _ms(c["pr_auc"]),
            _ms(c["delta_pr_auc"], 4),
            _ms(c["delta_recall_at_fpr"]),
            f"{c['folds_worse_pr_auc']}/15",
        ]
        for name, c in ab["configs"].items()
    ]
    out.append(
        _table(
            f"Ablations of {sel['selected']} (Δ = variant − full model, per fold)",
            ["variant", "PR-AUC", "ΔPR-AUC", "Δrecall@1%FPR", "folds worse"],
            rows,
        )
    )
    rows = [
        [col, _f(d["delta_pr_auc"], 4), d["decision"]] for col, d in ab["noise_decisions"].items()
    ]
    out.append(
        _table(
            f"Noise columns (kept out if ΔPR-AUC < {NOISE_MIN_GAIN})",
            ["column", "ΔPR-AUC when added alone", "decision"],
            rows,
        )
    )
    ms = ab["missing_sensor_consistency"]
    out.append(
        _table(
            f"OOF on dev rows with sensor_consistency missing ({ms['rows']} rows, {ms['positives']}"
            " positives), mean of 3 seeds",
            ["model", "PR-AUC", "ROC-AUC"],
            [
                ["full", ms["full"]["pr_auc_mean"], ms["full"]["roc_auc_mean"]],
                [
                    "minus sensor_payload",
                    ms["minus_sensor_payload"]["pr_auc_mean"],
                    ms["minus_sensor_payload"]["roc_auc_mean"],
                ],
            ],
        )
    )
    rb = m["robustness"]
    bs = rb["bootstrap"]
    out.append(
        _table(
            f"Account bootstrap ({bs['draws']} draws, {bs['unit']}; "
            f"skipped {bs['skipped_no_positives']})",
            ["metric", "2.5%", "50%", "97.5%"],
            [
                ["PR-AUC", bs["pr_auc"]["p2_5"], bs["pr_auc"]["p50"], bs["pr_auc"]["p97_5"]],
                [
                    "recall @ shipped threshold",
                    bs["recall_at_shipped_threshold"]["p2_5"],
                    bs["recall_at_shipped_threshold"]["p50"],
                    bs["recall_at_shipped_threshold"]["p97_5"],
                ],
            ],
        )
    )
    out.append(
        _table(
            "Learning curve (seed-1 folds, fraction of training accounts)",
            ["fraction", "PR-AUC"],
            [[f, _ms(v)] for f, v in rb["learning_curve"]["pr_auc"].items()],
        )
    )
    tp = rb["temporal"]
    out.append(
        _table(
            f"Temporal + grouped (train before {tp['cutoff'][:10]}, test from it; seed-1 folds)",
            ["setting", "PR-AUC"],
            [
                ["temporal + grouped", _ms(tp["temporal_pr_auc"])],
                ["grouped CV, same folds", _ms(tp["normal_cv_pr_auc_same_folds"])],
            ],
        )
    )
    out.append(
        _table(
            "Random row split vs grouped (shows account leakage)",
            ["model", "random StratifiedKFold", "grouped CV (15 folds)"],
            [
                [k, _ms(v["random_split_pr_auc"]), _ms(v["grouped_cv_pr_auc"])]
                for k, v in rb["random_split"].items()
            ],
        )
    )
    lk = m["lockbox_eval"]
    a, r = lk["at_shipped_threshold"], lk["rule_baseline"]
    out.append(
        _table(
            "Lockbox (evaluated once; dev model fitted on all dev rows)",
            ["model", "PR-AUC", "ROC-AUC", "Brier", "recall", "precision", "FPR", "flagged"],
            [
                [
                    f"{lk['model']} @ shipped threshold",
                    lk["pr_auc"],
                    lk["roc_auc"],
                    _f(lk["brier"], 4),
                    a["recall"],
                    a["precision"],
                    _f(a["fpr"], 4),
                    a["n_flagged"],
                ],
                [
                    "rule baseline",
                    "",
                    "",
                    "",
                    r["recall"],
                    r["precision"],
                    _f(r["fpr"], 4),
                    r["n_flagged"],
                ],
            ],
        )
    )
    fc = m["final"]
    rows = []
    for name, g in fc["gates"].items():
        if "op" in g:
            v = _f(g["value"], 4) if isinstance(g["value"], float) else str(g["value"])
            th = _f(g["threshold"], 4) if isinstance(g["threshold"], float) else g["threshold"]
            if name == "numeric_coef_sign_stability":
                v = f"min folds agreeing {g['value']}/15 over top {CHECK_TOP_COEFS} numeric"
                th = f"{th}/15"
            elif name == "stream_flag_rate_dev_vs_final":
                d = g["detail"]
                v = f"abs_diff={v} (dev={_f(d['dev'], 4)}, final={_f(d['final'], 4)})"
            cond = f"{g['op']} {th}"
        else:
            v, cond = str(g["value"]), ""
        rows.append([f"{g['id']} {name}", v, cond, "PASS" if g["pass"] else "FAIL"])
    rows.append(["**shipped**", fc["shipped"], "", ""])
    out.append(
        "### Final refit checks\n\n"
        "The final model (refit on all accounts) is shipped unless a gate fails; one-hot levels "
        "are excluded from the sign-stability gate.\n\n"
        + _table(None, ["gate", "value", "pass if", "result"], rows)
    )
    diag = fc["diagnostics"]["coef_sign_stability"]
    if isinstance(diag["value"], dict):
        rows = [[n, _f(d["coef"], 3), f"{d['folds_agree']}/15"] for n, d in diag["value"].items()]
        out.append(
            _table(
                "Top coefficients of the final model (standardised inputs)",
                ["feature", "coef", "fold models with same sign"],
                rows,
            )
        )
    return "\n".join(out)


# ----------------------------------------------------------------------------- main


def _show(path: Path) -> str:
    try:
        return path.relative_to(config.PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vigil.train", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write models/ and reports/ under this directory instead of the repo (for trial runs)",
    )
    args = parser.parse_args(argv)
    if args.out is None:
        model_path, meta_path = MODEL_PATH, META_PATH
        metrics_path, report_path = METRICS_PATH, REPORT_PATH
    else:
        out = args.out.resolve()
        model_path, meta_path = out / "models" / MODEL_PATH.name, out / "models" / META_PATH.name
        metrics_path = out / "reports" / METRICS_PATH.name
        report_path = out / "reports" / REPORT_PATH.name

    log("loading data and featurizing once (cached for evaluation)")
    raw = load_raw_csv(config.TRAIN_CSV)
    y = raw["label"].astype(int).to_numpy()
    data = Data(raw=raw, y=y, groups=raw["account_id"].to_numpy(), full=full_feature_frame(raw))
    heavy = heavy_accounts(raw, y)

    log("2.0 account-constant check (Amendment 1)")
    account_constant = step_account_constant(data)

    log("2.1 lockbox split")
    lockbox_info = step_lockbox(data)
    make_folds(data)

    log(f"2.2 grouped CV: {len(data.folds)} folds x {len(CANDIDATES)} candidates")
    cv = {}
    for kind in CANDIDATES:
        cv[kind] = run_cv(data, kind)
        log(f"  {kind:5s} PR-AUC {_ms(mean_std(cv[kind].values('pr_auc')))}")

    log("2.4 selection")
    selection = step_select(cv)
    selected = selection["selected"]
    log(
        f"  selected {selected} (hgb-lr {selection['hgb_minus_lr_mean_pr_auc']:+.4f}, "
        f"hgb wins {selection['hgb_wins']}/{selection['n_folds']})"
    )

    log("2.5 threshold")
    threshold = step_threshold(cv[selected], data.y_dev)
    t = threshold["threshold"]
    log(f"  shipped threshold {t:.4f} (spread {threshold['spread']:.4f})")

    log("2.6 ablations")
    ablations = step_ablations(data, selected, cv[selected])

    log("2.7 robustness: bootstrap, learning curve, temporal, random split")
    lc = step_learning_curve(data, selected, heavy)
    robustness = {
        "bootstrap": step_bootstrap(data, cv[selected], t),
        "learning_curve": lc,
        "temporal": step_temporal(data, selected, cv[selected]),
        "random_split": step_random_split(data, cv),
    }

    log("2.8 lockbox evaluation (once)")
    lockbox_eval, dev_model = step_lockbox_eval(data, selected, t)
    log(
        f"  lockbox PR-AUC {lockbox_eval['pr_auc']:.3f}, recall "
        f"{lockbox_eval['at_shipped_threshold']['recall']:.3f} at FPR "
        f"{lockbox_eval['at_shipped_threshold']['fpr']:.4f}"
    )

    log("2.9 final refit and checks")
    final_info, final_model = step_final_checks(data, selected, t, dev_model, lc, cv[selected])
    shipped_model = final_model if final_info["shipped"] == "final" else dev_model
    log(f"  shipping the {final_info['shipped']} model")

    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    metrics = {
        "created_at": created_at,
        "protocol": {
            "lockbox_seed": LOCKBOX_SEED,
            "cv_seeds": list(CV_SEEDS),
            "n_splits": N_SPLITS,
            "max_fpr": MAX_FPR,
            "heavy_rate": HEAVY_RATE,
        },
        "amendments": AMENDMENTS,
        "account_constant_check": account_constant,
        "lockbox_split": lockbox_info,
        "cv": {
            kind: {
                "summary": summarize(cv[kind]),
                "folds": cv[kind].fold_metrics,
                "pooled_oof": pooled(cv[kind], data.y_dev, t if kind == selected else None),
            }
            for kind in CANDIDATES
        },
        "selection": selection,
        "threshold": threshold,
        "ablations": ablations,
        "robustness": robustness,
        "lockbox_eval": lockbox_eval,
        "final": final_info,
    }
    metrics = jsonable(metrics)

    log("writing artifacts")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(shipped_model, model_path, compress=3)
    s = metrics["cv"][selected]["summary"]
    meta = {
        "model_version": MODEL_VERSION,
        "selected_model": selected,
        "shipped": final_info["shipped"],
        "threshold": t,
        "threshold_rule": THRESHOLD_RULE,
        "feature_columns": list(shipped_model[0].get_feature_names_out()),
        "numeric_features": list(shipped_model[0].numeric_columns()),
        "categorical_features": list(shipped_model[0].categorical_columns()),
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "train_data_sha256": sha256_file(config.TRAIN_CSV),
        "git_commit": git_commit(),
        "created_at": created_at,
        "metrics_summary": {
            "cv_15_folds": {
                k: {"mean": s[k]["mean"], "std": s[k]["std"]}
                for k in ("pr_auc", "roc_auc", "brier", "recall_at_fpr", "precision_at_fpr")
            },
            "lockbox": {
                "pr_auc": metrics["lockbox_eval"]["pr_auc"],
                "roc_auc": metrics["lockbox_eval"]["roc_auc"],
                "brier": metrics["lockbox_eval"]["brier"],
                **{
                    k: v
                    for k, v in metrics["lockbox_eval"]["at_shipped_threshold"].items()
                    if k != "threshold"
                },
            },
        },
        "amendments": AMENDMENTS,
        "artifact_sha256": sha256_file(model_path),
    }
    model_columns = [c for c in FEATURE_COLUMNS if c not in MODEL_EXCLUDED_FEATURES]
    assert meta["feature_columns"] == model_columns
    assert set(meta["numeric_features"]) <= set(NUMERIC_FEATURES)
    assert set(meta["categorical_features"]) <= set(CATEGORICAL_FEATURES)
    meta_json = jsonable(meta)
    meta_json["threshold"] = float(t)  # exact, not rounded: the stream compares scores to it
    meta_path.write_text(json.dumps(meta_json, indent=2) + "\n", encoding="utf-8", newline="\n")
    metrics_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    report_path.write_text(render_report(metrics), encoding="utf-8", newline="\n")
    size_kb = model_path.stat().st_size / 1024
    log(
        f"wrote {_show(model_path)} ({size_kb:.0f} KiB), {_show(meta_path)}, "
        f"{_show(metrics_path)}, {_show(report_path)}"
    )
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
