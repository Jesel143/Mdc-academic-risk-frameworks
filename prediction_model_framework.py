#!/usr/bin/env python3
"""Leak-free two-stage academic performance prediction framework.

The framework follows the supplied proposal:
  Stage 1: LinearRegression predicts Final_Rating from three period ratings.
  Stage 2: LogisticRegression predicts failure from Stage 1 predictions.
  Training forwarding: 5-fold out-of-fold predictions only.
  Evaluation: nested five-fold cascade validation plus one untouched hold-out partition.
  Independent testing: a separate labeled CSV/XLSX can be evaluated without retraining.

Expected CSV columns by default:
  record_id, department_code, Prelim, Pre_Midterm, Midterm, Final_Rating

Use `--help` for commands and options.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass

# Keep BLAS-backed numerical libraries stable in constrained desktop/PyCharm
# environments before NumPy, SciPy, or statsmodels are imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, train_test_split

try:
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
except ImportError as exc:  # pragma: no cover - clear runtime message
    raise SystemExit("statsmodels is required. Install the packages in requirements.txt.") from exc

LOGGER = logging.getLogger("prediction_model_framework")


@dataclass(frozen=True)
class ModelConfig:
    """Configuration kept in the serialized model bundle."""

    feature_columns: tuple[str, ...] = ("Prelim", "Pre_Midterm", "Midterm")
    target_column: str = "Final_Rating"
    department_column: str = "department_code"
    record_id_column: str = "record_id"
    passing_mark: float = 75.0
    probability_threshold: float = 0.50
    test_size: float = 0.20
    random_seed: int = 42
    oof_folds: int = 5
    max_iter: int = 1000
    score_lower_bound: float = 0.0
    score_upper_bound: float = 100.0


# Ensure bundles saved from `python prediction_model_framework.py` can be loaded
# by Streamlit/PyCharm processes that import this module normally.
ModelConfig.__module__ = "prediction_model_framework"


class SchemaError(ValueError):
    """Raised when an input dataset does not meet the declared schema."""


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def json_safe(value: Any) -> Any:
    """Convert NumPy and pandas values into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")


def validate_input_frame(df: pd.DataFrame, config: ModelConfig, require_target: bool = True) -> None:
    required = list(config.feature_columns) + [config.department_column]
    if require_target:
        required.append(config.target_column)
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {missing}")

    if df.empty:
        raise SchemaError("The input CSV contains no records.")

    numeric_columns = list(config.feature_columns)
    if require_target:
        numeric_columns.append(config.target_column)
    for column in numeric_columns:
        converted = pd.to_numeric(df[column], errors="coerce")
        if converted.isna().any():
            bad_count = int(converted.isna().sum())
            raise SchemaError(f"Column {column!r} contains {bad_count} non-numeric or missing values.")
        if not converted.between(config.score_lower_bound, config.score_upper_bound).all():
            raise SchemaError(
                f"Column {column!r} contains values outside "
                f"[{config.score_lower_bound}, {config.score_upper_bound}]."
            )

    if df[config.department_column].isna().any():
        raise SchemaError(f"Column {config.department_column!r} contains missing values.")

    if config.record_id_column in df.columns and df[config.record_id_column].duplicated().any():
        duplicates = int(df[config.record_id_column].duplicated().sum())
        raise SchemaError(f"{duplicates} duplicate values found in {config.record_id_column!r}.")


def add_outcome_column(df: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    result = df.copy()
    result[config.target_column] = pd.to_numeric(result[config.target_column])
    result["actual_fail"] = (result[config.target_column] < config.passing_mark).astype(int)
    return result


def make_stratify_labels(df: pd.DataFrame, config: ModelConfig) -> pd.Series:
    """Prefer department-by-outcome stratification, with a safe outcome fallback."""
    composite = (
        df[config.department_column].astype(str)
        + "__"
        + df["actual_fail"].astype(str)
    )
    if composite.value_counts().min() >= 2:
        return composite
    LOGGER.warning(
        "Some department/outcome strata have fewer than two records; "
        "falling back to outcome-only stratification."
    )
    if df["actual_fail"].value_counts().min() < 2:
        raise SchemaError("Both outcome classes need at least two records for a stratified split.")
    return df["actual_fail"]


def split_dataset(df: pd.DataFrame, config: ModelConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Prefer a declared, pre-existing split when it contains both expected partitions.
    # This preserves the workbook's untouched hold-out instead of reshuffling it.
    source_split_column = "source_split"
    if source_split_column in df.columns:
        labels = df[source_split_column].astype(str).str.strip().str.lower()
        recognized = set(labels.dropna().unique())
        if {"training", "hold-out"}.issubset(recognized):
            train = df.loc[labels == "training"].copy()
            holdout = df.loc[labels == "hold-out"].copy()
            if len(train) and len(holdout):
                LOGGER.info(
                    "Using supplied source split: %d training and %d hold-out records.",
                    len(train),
                    len(holdout),
                )
                return train.reset_index(drop=True), holdout.reset_index(drop=True)

    # Fallback for generic datasets without a declared split.
    stratify = make_stratify_labels(df, config)
    train, holdout = train_test_split(
        df,
        test_size=config.test_size,
        random_state=config.random_seed,
        stratify=stratify,
    )
    return train.reset_index(drop=True), holdout.reset_index(drop=True)


def design_matrix(df: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    return df.loc[:, list(config.feature_columns)].astype(float)


def fit_stage1_ols(train: pd.DataFrame, config: ModelConfig) -> tuple[LinearRegression, Any, dict[str, Any]]:
    x = design_matrix(train, config)
    y = train[config.target_column].astype(float)
    stage1 = LinearRegression().fit(x, y)
    ols = sm.OLS(y, sm.add_constant(x, has_constant="add")).fit()

    vif_matrix = sm.add_constant(x, has_constant="add")
    vif = {}
    for idx, column in enumerate(vif_matrix.columns):
        if column == "const":
            continue
        vif[column] = float(variance_inflation_factor(vif_matrix.values, idx))

    standardized_x = (x - x.mean()) / x.std(ddof=0)
    standardized_y = (y - y.mean()) / y.std(ddof=0)
    standardized_ols = sm.OLS(
        standardized_y,
        sm.add_constant(standardized_x, has_constant="add"),
    ).fit()
    standardized_betas = {
        column: float(standardized_ols.params[column]) for column in config.feature_columns
    }

    diagnostics = {
        "coefficients": {column: float(value) for column, value in zip(config.feature_columns, stage1.coef_)},
        "intercept": float(stage1.intercept_),
        "p_values": {column: float(ols.pvalues[column]) for column in config.feature_columns},
        "confidence_intervals_95": {
            column: [float(v) for v in ols.conf_int().loc[column].tolist()]
            for column in config.feature_columns
        },
        "vif": vif,
        "standardized_betas": standardized_betas,
        "statsmodels_r_squared": float(ols.rsquared),
        "statsmodels_adjusted_r_squared": float(ols.rsquared_adj),
    }
    return stage1, ols, diagnostics


def make_stage1_oof_predictions(train: pd.DataFrame, config: ModelConfig) -> np.ndarray:
    """Create leakage-controlled Stage 1 predictions for every training row."""
    x = design_matrix(train, config)
    y = train[config.target_column].astype(float)
    if len(train) < config.oof_folds:
        raise ValueError("The training partition must contain at least oof_folds records.")
    inner_cv = KFold(
        n_splits=config.oof_folds,
        shuffle=True,
        random_state=config.random_seed,
    )
    return cross_val_predict(
        LinearRegression(),
        x,
        y,
        cv=inner_cv,
        method="predict",
    )


def _mean_sd(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def cross_validate_cascade(
    train: pd.DataFrame,
    config: ModelConfig,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate the complete cascade with leakage-safe outer five-fold CV.

    The outer validation fold is never used to fit either stage. Within each
    outer-training partition, Stage 2 is fitted only on inner OOF Stage 1
    predictions. This is the defensible validation estimate for the cascade.
    """
    y_class = train["actual_fail"].astype(int).to_numpy()
    class_counts = np.bincount(y_class)
    if len(class_counts) < 2 or class_counts.min() < config.oof_folds:
        raise ValueError(
            "Each risk class needs at least oof_folds records for cascade cross-validation."
        )

    outer_cv = StratifiedKFold(
        n_splits=config.oof_folds,
        shuffle=True,
        random_state=config.random_seed,
    )
    all_predictions = []
    fold_results = []

    for fold_number, (outer_train_idx, outer_valid_idx) in enumerate(
        outer_cv.split(train, y_class), start=1
    ):
        outer_train = train.iloc[outer_train_idx].reset_index(drop=True)
        outer_valid = train.iloc[outer_valid_idx].reset_index(drop=True)

        stage1 = LinearRegression().fit(
            design_matrix(outer_train, config),
            outer_train[config.target_column].astype(float),
        )
        inner_oof_rating = make_stage1_oof_predictions(outer_train, config)
        stage2 = LogisticRegression(
            solver="lbfgs",
            max_iter=config.max_iter,
            random_state=config.random_seed,
        ).fit(inner_oof_rating.reshape(-1, 1), outer_train["actual_fail"].astype(int))

        predicted_rating = stage1.predict(design_matrix(outer_valid, config))
        failure_probability = stage2.predict_proba(predicted_rating.reshape(-1, 1))[:, 1]
        actual_rating = outer_valid[config.target_column].astype(float).to_numpy()
        actual_fail = outer_valid["actual_fail"].astype(int).to_numpy()

        stage1_metrics = {
            "r_squared": float(r2_score(actual_rating, predicted_rating)),
            "mae": float(mean_absolute_error(actual_rating, predicted_rating)),
            "rmse": float(np.sqrt(mean_squared_error(actual_rating, predicted_rating))),
        }
        stage2_metrics = classification_metrics(
            actual_fail,
            failure_probability,
            config.probability_threshold,
        )
        fold_results.append({
            "fold": fold_number,
            "n_train": int(len(outer_train)),
            "n_validation": int(len(outer_valid)),
            "stage1": stage1_metrics,
            "stage2": stage2_metrics,
        })

        fold_predictions = outer_valid.copy()
        fold_predictions["cv_fold"] = fold_number
        fold_predictions["predicted_final_rating"] = predicted_rating
        fold_predictions["failure_probability"] = failure_probability
        fold_predictions["predicted_fail"] = (
            failure_probability >= config.probability_threshold
        ).astype(int)
        fold_predictions["risk_tier"] = assign_risk_tier(
            predicted_rating,
            failure_probability,
            config,
        )
        all_predictions.append(fold_predictions)

    pooled_predictions = pd.concat(all_predictions, ignore_index=True)
    pooled_stage1_actual = pooled_predictions[config.target_column].astype(float).to_numpy()
    pooled_stage1_predicted = pooled_predictions["predicted_final_rating"].astype(float).to_numpy()
    pooled_fail_actual = pooled_predictions["actual_fail"].astype(int).to_numpy()
    pooled_probability = pooled_predictions["failure_probability"].astype(float).to_numpy()

    stage1_fold_values = {
        metric: [fold["stage1"][metric] for fold in fold_results]
        for metric in ("r_squared", "mae", "rmse")
    }
    stage2_fold_values = {
        metric: [
            fold["stage2"][metric]
            for fold in fold_results
            if fold["stage2"].get(metric) is not None
        ]
        for metric in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")
    }
    pooled_classification = classification_metrics(
        pooled_fail_actual,
        pooled_probability,
        config.probability_threshold,
    )
    pooled_classification["brier_score"] = float(
        brier_score_loss(pooled_fail_actual, pooled_probability)
    )

    summary = {
        "n_records": int(len(train)),
        "folds": int(config.oof_folds),
        "stage1_mean_sd": {metric: _mean_sd(values) for metric, values in stage1_fold_values.items()},
        "stage2_mean_sd": {
            metric: _mean_sd(values)
            for metric, values in stage2_fold_values.items()
            if values
        },
        "pooled_outer_fold_metrics": {
            "stage1": {
                "r_squared": float(r2_score(pooled_stage1_actual, pooled_stage1_predicted)),
                "mae": float(mean_absolute_error(pooled_stage1_actual, pooled_stage1_predicted)),
                "rmse": float(np.sqrt(mean_squared_error(pooled_stage1_actual, pooled_stage1_predicted))),
            },
            "stage2": pooled_classification,
        },
        "interpretation": (
            "Each record was evaluated in an outer fold that was not used to fit either stage. "
            "Within each outer training partition, Stage 2 used inner out-of-fold Stage 1 predictions."
        ),
    }
    return {"fold_results": fold_results, "summary": summary}, pooled_predictions


def fit_stage2_models(
    train: pd.DataFrame,
    config: ModelConfig,
    stage1: LinearRegression,
) -> tuple[LogisticRegression, Any, LogisticRegression, np.ndarray, dict[str, Any]]:
    x = design_matrix(train, config)
    y = train["actual_fail"].astype(int).to_numpy()

    if config.oof_folds < 2:
        raise ValueError("oof_folds must be at least 2.")
    if np.bincount(y).min() < config.oof_folds:
        raise ValueError("Each outcome class needs at least oof_folds records for OOF prediction.")

    # OOF predictions prevent each training row's target from influencing its forwarded feature.
    oof_predicted_rating = make_stage1_oof_predictions(train, config)
    stage2_x = oof_predicted_rating.reshape(-1, 1)
    stage2 = LogisticRegression(
        solver="lbfgs",
        max_iter=config.max_iter,
        random_state=config.random_seed,
    ).fit(stage2_x, y)
    stage2_stats = sm.Logit(y, sm.add_constant(stage2_x, has_constant="add")).fit(disp=False)

    baseline_cv = StratifiedKFold(
        n_splits=config.oof_folds,
        shuffle=True,
        random_state=config.random_seed,
    )
    baseline = LogisticRegression(
        solver="lbfgs",
        max_iter=config.max_iter,
        random_state=config.random_seed,
    ).fit(x, y)
    baseline_oof_prob = cross_val_predict(
        baseline,
        x,
        y,
        cv=baseline_cv,
        method="predict_proba",
    )[:, 1]

    null_log_likelihood = float(np.sum(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean())))
    fitted_log_likelihood = float(stage2_stats.llf)
    mcfadden = 1.0 - (fitted_log_likelihood / null_log_likelihood)
    diagnostics = {
        "coefficient_forwarded_predicted_rating": float(stage2.coef_[0, 0]),
        "intercept": float(stage2.intercept_[0]),
        "odds_ratio_forwarded_predicted_rating": float(math.exp(stage2.coef_[0, 0])),
        "statsmodels_p_value": float(stage2_stats.pvalues[1]),
        "statsmodels_confidence_interval_95": [float(v) for v in np.asarray(stage2_stats.conf_int())[1].tolist()],
        "mcfadden_pseudo_r_squared": mcfadden,
        "oof_predicted_rating_summary": {
            "mean": float(np.mean(oof_predicted_rating)),
            "std": float(np.std(oof_predicted_rating)),
            "min": float(np.min(oof_predicted_rating)),
            "max": float(np.max(oof_predicted_rating)),
        },
        "baseline_oof_probability_summary": {
            "mean": float(np.mean(baseline_oof_prob)),
            "std": float(np.std(baseline_oof_prob)),
        },
    }
    return stage2, stage2_stats, baseline, oof_predicted_rating, diagnostics


def adjusted_r2(r2: float, n: int, p: int) -> float | None:
    denominator = n - p - 1
    if denominator <= 0:
        return None
    return float(1 - (1 - r2) * (n - 1) / denominator)


def classification_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) else None
    auc = float(roc_auc_score(y_true, probability)) if len(np.unique(y_true)) == 2 else None
    return {
        "threshold": float(threshold),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": auc,
    }


def evaluate_holdout(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    config: ModelConfig,
    stage1: LinearRegression,
    stage2: LogisticRegression,
    baseline: LogisticRegression,
) -> tuple[dict[str, Any], pd.DataFrame]:
    x_holdout = design_matrix(holdout, config)
    y_rating = holdout[config.target_column].astype(float).to_numpy()
    y_fail = holdout["actual_fail"].astype(int).to_numpy()
    predicted_rating = stage1.predict(x_holdout)
    failure_probability = stage2.predict_proba(predicted_rating.reshape(-1, 1))[:, 1]
    baseline_probability = baseline.predict_proba(x_holdout)[:, 1]

    stage1_r2 = r2_score(y_rating, predicted_rating)
    output = {
        "n_train": int(len(train)),
        "n_holdout": int(len(holdout)),
        "failure_rate_all": float(pd.concat([train, holdout])["actual_fail"].mean()),
        "stage1": {
            "r_squared": float(stage1_r2),
            "adjusted_r_squared": adjusted_r2(stage1_r2, len(holdout), len(config.feature_columns)),
            "mae": float(mean_absolute_error(y_rating, predicted_rating)),
            "rmse": float(np.sqrt(mean_squared_error(y_rating, predicted_rating))),
        },
        "stage2": classification_metrics(y_fail, failure_probability, config.probability_threshold),
        "single_stage_logistic_baseline": classification_metrics(
            y_fail, baseline_probability, config.probability_threshold
        ),
    }

    contingency = pd.crosstab(holdout[config.department_column], holdout["actual_fail"])
    if contingency.shape[0] >= 2 and contingency.shape[1] >= 2:
        chi2, p_value, dof, _ = chi2_contingency(contingency)
        n = contingency.to_numpy().sum()
        min_dim = min(contingency.shape) - 1
        cramers_v = float(np.sqrt((chi2 / n) / min_dim)) if min_dim > 0 else None
        output["department_failure_association"] = {
            "chi_squared": float(chi2),
            "p_value": float(p_value),
            "degrees_of_freedom": int(dof),
            "cramers_v": cramers_v,
        }
    else:
        output["department_failure_association"] = None

    predictions = holdout.copy()
    predictions["predicted_final_rating"] = predicted_rating
    predictions["failure_probability"] = failure_probability
    predictions["predicted_fail"] = (failure_probability >= config.probability_threshold).astype(int)
    predictions["risk_tier"] = assign_risk_tier(predicted_rating, failure_probability, config)
    return output, predictions


def assign_risk_tier(
    predicted_rating: np.ndarray,
    failure_probability: np.ndarray,
    config: ModelConfig,
) -> np.ndarray:
    return np.select(
        [
            (predicted_rating < config.passing_mark)
            | (failure_probability >= config.probability_threshold),
            (predicted_rating >= config.passing_mark) & (predicted_rating < 80.0),
        ],
        ["High Risk / Fail", "At-Risk"],
        default="Low Risk / Not At-Risk",
    )


def read_tabular_input(input_path: Path) -> pd.DataFrame:
    """Read CSV or Excel input without changing the declared schema."""
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)
    raise ValueError("Input must be a CSV, XLSX, or XLS file.")


def evaluate_labeled_dataset(
    input_path: Path,
    bundle_path: Path,
    output_dir: Path,
) -> None:
    """Evaluate a frozen cascade on an independent labeled dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(bundle_path)
    config: ModelConfig = bundle["config"]
    raw = read_tabular_input(input_path)
    validate_input_frame(raw, config, require_target=True)
    df = add_outcome_column(raw, config)
    x = design_matrix(df, config)
    actual_rating = df[config.target_column].astype(float).to_numpy()
    actual_fail = df["actual_fail"].astype(int).to_numpy()
    predicted_rating = bundle["stage1_model"].predict(x)
    failure_probability = bundle["stage2_model"].predict_proba(
        predicted_rating.reshape(-1, 1)
    )[:, 1]
    metrics = {
        "dataset": str(input_path),
        "n_records": int(len(df)),
        "stage1": {
            "r_squared": float(r2_score(actual_rating, predicted_rating)),
            "mae": float(mean_absolute_error(actual_rating, predicted_rating)),
            "rmse": float(np.sqrt(mean_squared_error(actual_rating, predicted_rating))),
        },
        "stage2": classification_metrics(
            actual_fail,
            failure_probability,
            config.probability_threshold,
        ),
        "brier_score": float(brier_score_loss(actual_fail, failure_probability)),
        "interpretation": (
            "This evaluation used the frozen model bundle. The independent labeled dataset "
            "was not used for fitting, preprocessing estimation, threshold selection, or retraining."
        ),
    }
    predictions = df.copy()
    predictions["predicted_final_rating"] = predicted_rating
    predictions["failure_probability"] = failure_probability
    predictions["predicted_fail"] = (
        failure_probability >= config.probability_threshold
    ).astype(int)
    predictions["risk_tier"] = assign_risk_tier(
        predicted_rating,
        failure_probability,
        config,
    )
    write_json(output_dir / "independent_test_metrics.json", metrics)
    predictions.to_csv(output_dir / "independent_test_predictions.csv", index=False)
    LOGGER.info("Independent labeled evaluation complete. Results written to %s", output_dir)
    LOGGER.info("Independent Stage 1 RMSE: %.3f", metrics["stage1"]["rmse"])
    LOGGER.info("Independent Stage 2 ROC-AUC: %s", metrics["stage2"]["roc_auc"])


def train_and_evaluate(input_csv: Path, output_dir: Path, config: ModelConfig) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Loading dataset: %s", input_csv)
    raw = read_tabular_input(input_csv)
    validate_input_frame(raw, config, require_target=True)
    df = add_outcome_column(raw, config)
    train, holdout = split_dataset(df, config)

    cross_validation, cross_validation_predictions = cross_validate_cascade(train, config)
    stage1, stage1_stats, stage1_diagnostics = fit_stage1_ols(train, config)
    stage2, stage2_stats, baseline, oof_predicted_rating, stage2_diagnostics = fit_stage2_models(
        train, config, stage1
    )
    metrics, predictions = evaluate_holdout(train, holdout, config, stage1, stage2, baseline)

    metrics["configuration"] = asdict(config)
    metrics["cross_validation"] = cross_validation
    metrics["stage1_diagnostics"] = stage1_diagnostics
    metrics["stage2_diagnostics"] = stage2_diagnostics
    metrics["data_quality"] = {
        "records_input": int(len(raw)),
        "records_train": int(len(train)),
        "records_holdout": int(len(holdout)),
        "pass_count": int((df["actual_fail"] == 0).sum()),
        "fail_count": int((df["actual_fail"] == 1).sum()),
    }

    bundle = {
        "config": config,
        "stage1_model": stage1,
        "stage2_model": stage2,
        "baseline_model": baseline,
        "training_columns": list(config.feature_columns),
        "training_rows": int(len(train)),
        "stage1_statsmodels_summary": stage1_stats.summary().as_text(),
        "stage2_statsmodels_summary": stage2_stats.summary().as_text(),
        "cross_validation_summary": cross_validation["summary"],
    }
    joblib.dump(bundle, output_dir / "model_bundle.joblib")
    write_json(output_dir / "metrics.json", metrics)
    predictions.to_csv(output_dir / "holdout_predictions.csv", index=False)
    cross_validation_predictions.to_csv(
        output_dir / "cross_validation_predictions.csv",
        index=False,
    )
    pd.DataFrame({"oof_predicted_rating": oof_predicted_rating}).to_csv(
        output_dir / "training_oof_predictions.csv", index=False
    )

    LOGGER.info("Training complete. Results written to %s", output_dir)
    LOGGER.info("Hold-out Stage 1 RMSE: %.3f", metrics["stage1"]["rmse"])
    LOGGER.info("Hold-out Stage 2 ROC-AUC: %.3f", metrics["stage2"]["roc_auc"])


def score_new_data(input_csv: Path, bundle_path: Path, output_csv: Path) -> None:
    bundle = joblib.load(bundle_path)
    config: ModelConfig = bundle["config"]
    raw = read_tabular_input(input_csv)
    validate_input_frame(raw, config, require_target=False)
    x = design_matrix(raw, config)
    predicted_rating = bundle["stage1_model"].predict(x)
    failure_probability = bundle["stage2_model"].predict_proba(predicted_rating.reshape(-1, 1))[:, 1]
    output = raw.copy()
    output["predicted_final_rating"] = predicted_rating
    output["failure_probability"] = failure_probability
    output["predicted_fail"] = (failure_probability >= config.probability_threshold).astype(int)
    output["risk_tier"] = assign_risk_tier(predicted_rating, failure_probability, config)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_csv, index=False)
    LOGGER.info("Scored %d records: %s", len(output), output_csv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and evaluate the cascade on one CSV.")
    train_parser.add_argument("--input", required=True, type=Path, help="CSV containing ratings and final outcomes.")
    train_parser.add_argument("--output-dir", required=True, type=Path, help="Directory for models and results.")
    train_parser.add_argument("--threshold", type=float, default=0.50, help="Failure probability cutoff.")
    train_parser.add_argument("--passing-mark", type=float, default=75.0, help="Institutional passing mark.")

    score_parser = subparsers.add_parser("score", help="Score new records using a saved model bundle.")
    score_parser.add_argument("--input", required=True, type=Path, help="CSV or Excel containing predictor columns.")
    score_parser.add_argument("--bundle", required=True, type=Path, help="Path to model_bundle.joblib.")
    score_parser.add_argument("--output", required=True, type=Path, help="Destination CSV for predictions.")

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a frozen model on a separate labeled dataset.",
    )
    evaluate_parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Independent CSV or Excel containing predictors and Final_Rating.",
    )
    evaluate_parser.add_argument(
        "--bundle",
        required=True,
        type=Path,
        help="Path to the frozen model_bundle.joblib.",
    )
    evaluate_parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for independent metrics and predictions.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    if args.command == "train":
        config = ModelConfig(
            passing_mark=args.passing_mark,
            probability_threshold=args.threshold,
        )
        train_and_evaluate(args.input, args.output_dir, config)
    elif args.command == "score":
        score_new_data(args.input, args.bundle, args.output)
    elif args.command == "evaluate":
        evaluate_labeled_dataset(args.input, args.bundle, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.modules.setdefault("prediction_model_framework", sys.modules[__name__])
    sys.exit(main())
