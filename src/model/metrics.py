"""Binary metrics, Platt calibration, and F2 threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def probability_to_logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def fit_platt_calibrator(
    raw_probability: np.ndarray,
    y_true: np.ndarray,
    random_state: int = 42,
) -> LogisticRegression:
    calibrator = LogisticRegression(
        C=1_000_000.0,
        max_iter=2_000,
        solver="lbfgs",
        random_state=random_state,
    )
    return calibrator.fit(probability_to_logit(raw_probability), y_true)


def apply_platt_calibrator(
    calibrator: LogisticRegression,
    raw_probability: np.ndarray,
) -> np.ndarray:
    return calibrator.predict_proba(probability_to_logit(raw_probability))[:, 1]


def select_f2_threshold(
    y_true: np.ndarray,
    probability: np.ndarray,
) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if thresholds.size == 0:
        return 0.5, 0.0
    f2_values = (
        (5 * precision[:-1] * recall[:-1])
        / np.maximum(4 * precision[:-1] + recall[:-1], 1e-12)
    )
    best_index = int(np.argmax(f2_values))
    return float(thresholds[best_index]), float(f2_values[best_index])


def binary_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_true_array = np.asarray(y_true, dtype=int)
    probability_array = np.asarray(probability, dtype=float)
    predicted = (probability_array >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true_array,
        predicted,
        labels=[0, 1],
    ).ravel()
    return {
        "pr_auc": float(average_precision_score(y_true_array, probability_array)),
        "roc_auc": float(roc_auc_score(y_true_array, probability_array)),
        "brier": float(brier_score_loss(y_true_array, probability_array)),
        "precision": float(precision_score(y_true_array, predicted, zero_division=0)),
        "recall": float(recall_score(y_true_array, predicted, zero_division=0)),
        "f2": float(fbeta_score(y_true_array, predicted, beta=2, zero_division=0)),
        "threshold": float(threshold),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "predicted_positive": int(predicted.sum()),
        "actual_positive": int(y_true_array.sum()),
        "rows": int(y_true_array.size),
    }
