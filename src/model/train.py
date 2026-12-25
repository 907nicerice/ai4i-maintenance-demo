"""Train, calibrate, evaluate, explain, and export the five AI4I models."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.prepare_data import normalize_failure_labels, sha256_file
from src.data.schema import FEATURE_DISPLAY_NAMES, FEATURE_NAMES
from src.model.bundle import ModelBundle, TargetModel
from src.model.features import build_features
from src.model.metrics import (
    apply_platt_calibrator,
    binary_metrics,
    fit_platt_calibrator,
    select_f2_threshold,
)
from src.model.sampling import uniform_oversample_indices


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_random_forest(
    config: dict[str, Any],
    max_depth: int | None,
    class_weight: str | dict[int, float] | None,
) -> RandomForestClassifier:
    rf = config["random_forest"]
    return RandomForestClassifier(
        n_estimators=int(rf["n_estimators"]),
        max_depth=max_depth,
        min_samples_leaf=int(rf["min_samples_leaf"]),
        max_features=rf["max_features"],
        class_weight=class_weight,
        random_state=int(config["random_state"]),
        n_jobs=int(rf["n_jobs"]),
    )


def sampled_training_data(
    X: pd.DataFrame,
    y: pd.Series,
    target: dict[str, Any],
    config: dict[str, Any],
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray, dict[str, int]]:
    if not target["oversample"]:
        indices = np.arange(len(y), dtype=int)
        info = {
            "original_positive": int(y.sum()),
            "added_positive": 0,
            "final_positive": int(y.sum()),
            "min_copies_per_source": 1,
            "max_copies_per_source": 1,
        }
        return X, y, indices, info
    sampling = uniform_oversample_indices(
        y.to_numpy(),
        target_positive=int(config["sampling"]["target_positive"]),
        random_state=random_state,
    )
    indices = sampling.selected_indices
    return X.iloc[indices], y.iloc[indices], indices, sampling.info


def cross_validate_depths(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    n_splits = int(config["n_splits"])
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=int(config["random_state"]),
    )
    outputs: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    for max_depth in config["random_forest"]["max_depth_candidates"]:
        key = str(max_depth)
        oof = np.full(len(y_train), np.nan, dtype=float)
        fold_sampling: list[dict[str, Any]] = []
        for fold, (fit_positions, validation_positions) in enumerate(
            splitter.split(X_train, y_train),
            start=1,
        ):
            X_fit = X_train.iloc[fit_positions]
            y_fit = y_train.iloc[fit_positions]
            X_fit_balanced, y_fit_balanced, _, info = sampled_training_data(
                X_fit,
                y_fit,
                target,
                config,
                random_state=int(config["random_state"]) + fold,
            )
            estimator = make_random_forest(
                config,
                max_depth=max_depth,
                class_weight=target["class_weight"],
            )
            estimator.fit(X_fit_balanced, y_fit_balanced)
            oof[validation_positions] = estimator.predict_proba(
                X_train.iloc[validation_positions]
            )[:, 1]
            fold_sampling.append({"fold": fold, **info})

        if np.isnan(oof).any():
            raise RuntimeError("Out-of-fold predictions contain missing values.")
        pr_auc = float(average_precision_score(y_train, oof))
        outputs[key] = oof
        rows.append(
            {
                "max_depth": "None" if max_depth is None else int(max_depth),
                "oof_pr_auc_raw": pr_auc,
                "fold_sampling": fold_sampling,
            }
        )
    return outputs, rows


def choose_depth(
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    best_score = max(item["oof_pr_auc_raw"] for item in candidates)
    tied = [
        item
        for item in candidates
        if abs(item["oof_pr_auc_raw"] - best_score) <= 1e-12
    ]
    return min(
        tied,
        key=lambda item: 0 if item["max_depth"] == 8 else 1,
    )


def reliability_from_oof_pr_auc(pr_auc: float) -> str:
    if pr_auc < 0.2:
        return "low"
    if pr_auc < 0.5:
        return "medium"
    return "high"


def evaluate_baselines(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    splitter = StratifiedKFold(
        n_splits=int(config["n_splits"]),
        shuffle=True,
        random_state=int(config["random_state"]),
    )
    rows: list[dict[str, Any]] = []
    for target_code, label in [
        ("overall", "Machine failure"),
        ("HDF", "HDF"),
        ("PWF", "PWF"),
        ("OSF", "OSF"),
    ]:
        y = y_train[label].to_numpy(dtype=int)
        model_specs = {
            "logistic_regression": lambda: Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2_000,
                            random_state=int(config["random_state"]),
                        ),
                    ),
                ]
            ),
            "decision_tree": lambda: DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=int(config["random_state"]),
            ),
            "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.05,
                max_depth=8,
                min_samples_leaf=10,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=int(config["random_state"]),
            ),
        }
        for model_name, factory in model_specs.items():
            oof = np.full(len(y), np.nan, dtype=float)
            for fit_positions, validation_positions in splitter.split(X_train, y):
                estimator = factory()
                X_fit = X_train.iloc[fit_positions]
                y_fit = y[fit_positions]
                if model_name == "hist_gradient_boosting":
                    weights = compute_sample_weight("balanced", y_fit)
                    estimator.fit(X_fit, y_fit, sample_weight=weights)
                else:
                    estimator.fit(X_fit, y_fit)
                oof[validation_positions] = estimator.predict_proba(
                    X_train.iloc[validation_positions]
                )[:, 1]
            rows.append(
                {
                    "target": target_code,
                    "model": model_name,
                    "oof_pr_auc_raw": float(average_precision_score(y, oof)),
                }
            )
    return rows


def train_one_target(
    target_code: str,
    label_column: str,
    target: dict[str, Any],
    config: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train_udi: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_udi: pd.Series,
    final_sampling_dir: Path,
) -> tuple[TargetModel, dict[str, Any]]:
    print(f"[{target_code}] cross-validating max_depth candidates", flush=True)
    oof_by_depth, candidates = cross_validate_depths(
        X_train,
        y_train,
        target,
        config,
    )
    selected = choose_depth(candidates)
    selected_key = str(
        None if selected["max_depth"] == "None" else selected["max_depth"]
    )
    if selected_key == "8":
        selected_key = "8"
    oof_raw = oof_by_depth[selected_key]
    calibrator = fit_platt_calibrator(
        oof_raw,
        y_train.to_numpy(dtype=int),
        random_state=int(config["random_state"]),
    )
    oof_calibrated = apply_platt_calibrator(calibrator, oof_raw)
    threshold, oof_best_f2 = select_f2_threshold(
        y_train.to_numpy(dtype=int),
        oof_calibrated,
    )

    print(
        f"[{target_code}] fitting final model with max_depth={selected['max_depth']}",
        flush=True,
    )
    X_final, y_final, selected_indices, final_sampling = sampled_training_data(
        X_train,
        y_train,
        target,
        config,
        random_state=int(config["random_state"]),
    )
    final_estimator = make_random_forest(
        config,
        max_depth=(
            None if selected["max_depth"] == "None" else int(selected["max_depth"])
        ),
        class_weight=target["class_weight"],
    )
    final_estimator.fit(X_final, y_final)

    if target["oversample"]:
        source_counts = (
            pd.Series(selected_indices)
            .value_counts()
            .sort_index()
        )
        positive_position_set = set(np.flatnonzero(y_train.to_numpy() == 1))
        sampling_rows = []
        for position, copies in source_counts.items():
            if int(position) in positive_position_set:
                sampling_rows.append(
                    {
                        "UDI": int(train_udi.iloc[int(position)]),
                        "copies_including_original": int(copies),
                    }
                )
        pd.DataFrame(sampling_rows).to_csv(
            final_sampling_dir / f"{target_code}_final_sampling.csv",
            index=False,
        )

    test_raw = final_estimator.predict_proba(X_test)[:, 1]
    test_calibrated = apply_platt_calibrator(calibrator, test_raw)
    test_metrics = binary_metrics(
        y_test.to_numpy(dtype=int),
        test_calibrated,
        threshold,
    )
    oof_metrics = binary_metrics(
        y_train.to_numpy(dtype=int),
        oof_calibrated,
        threshold,
    )

    importance_order = np.argsort(final_estimator.feature_importances_)[::-1]
    importance = [
        {
            "feature": FEATURE_NAMES[int(index)],
            "display_name": FEATURE_DISPLAY_NAMES[FEATURE_NAMES[int(index)]],
            "importance": float(final_estimator.feature_importances_[int(index)]),
        }
        for index in importance_order
    ]

    target_model = TargetModel(
        code=target_code,
        label_column=label_column,
        estimator=final_estimator,
        calibrator=calibrator,
        threshold=threshold,
        sampling=final_sampling,
        metrics=test_metrics,
        global_feature_importance=importance,
        reliability=reliability_from_oof_pr_auc(
            float(selected["oof_pr_auc_raw"])
        ),
        oof_pr_auc_raw=float(selected["oof_pr_auc_raw"]),
    )
    artifact = {
        "target": target_code,
        "depth_candidates": candidates,
        "selected_max_depth": selected["max_depth"],
        "oof_pr_auc_raw_selected": selected["oof_pr_auc_raw"],
        "oof_best_f2": oof_best_f2,
        "oof_metrics": oof_metrics,
        "test_metrics": test_metrics,
        "final_sampling": final_sampling,
        "calibration_coefficient": float(calibrator.coef_[0, 0]),
        "calibration_intercept": float(calibrator.intercept_[0]),
        "oof_predictions": pd.DataFrame(
            {
                "target": target_code,
                "UDI": train_udi.to_numpy(dtype=int),
                "actual": y_train.to_numpy(dtype=int),
                "raw_probability": oof_raw,
                "calibrated_probability": oof_calibrated,
                "alert": (oof_calibrated >= threshold).astype(int),
            }
        ),
        "test_predictions": pd.DataFrame(
            {
                "target": target_code,
                "UDI": test_udi.to_numpy(dtype=int),
                "actual": y_test.to_numpy(dtype=int),
                "raw_probability": test_raw,
                "calibrated_probability": test_calibrated,
                "alert": (test_calibrated >= threshold).astype(int),
            }
        ),
    }
    return target_model, artifact


def positive_shap_matrix(values: Any, n_features: int) -> np.ndarray:
    if isinstance(values, list):
        if len(values) != 2:
            raise ValueError("Expected binary SHAP output.")
        array = np.asarray(values[1])
    else:
        array = np.asarray(values)
    if array.ndim == 3:
        if array.shape[-1] == 2:
            array = array[:, :, 1]
        elif array.shape[0] == 2:
            array = array[1, :, :]
        else:
            raise ValueError(f"Unsupported SHAP shape: {array.shape}")
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != n_features:
        raise ValueError(f"Unexpected SHAP matrix shape: {array.shape}")
    return array.astype(float)


def compute_shap_importance(
    bundle: ModelBundle,
    X_test: pd.DataFrame,
    output_path: Path,
    sample_size: int = 100,
) -> pd.DataFrame:
    sample = X_test.sample(
        n=min(sample_size, len(X_test)),
        random_state=bundle.random_seed,
    )
    rows = []
    for code, target in bundle.targets.items():
        print(f"[{code}] computing SHAP feature importance", flush=True)
        explainer = shap.TreeExplainer(target.estimator)
        values = explainer.shap_values(sample, check_additivity=False)
        matrix = positive_shap_matrix(values, len(FEATURE_NAMES))
        mean_abs = np.mean(np.abs(matrix), axis=0)
        order = np.argsort(mean_abs)[::-1]
        for rank, index in enumerate(order, start=1):
            rows.append(
                {
                    "target": code,
                    "rank": rank,
                    "feature": FEATURE_NAMES[int(index)],
                    "display_name": FEATURE_DISPLAY_NAMES[FEATURE_NAMES[int(index)]],
                    "mean_abs_shap": float(mean_abs[int(index)]),
                    "sample_size": int(len(sample)),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)
    return result


def make_evaluation_plots(
    test_predictions: pd.DataFrame,
    output_dir: Path,
) -> None:
    from sklearn.metrics import precision_recall_curve

    targets = ["overall", "HDF", "PWF", "OSF"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    axes_flat = axes.ravel()
    for index, target in enumerate(targets):
        frame = test_predictions[test_predictions["target"] == target]
        precision, recall, _ = precision_recall_curve(
            frame["actual"],
            frame["calibrated_probability"],
        )
        axes_flat[index].plot(recall, precision)
        axes_flat[index].set_title(target)
        axes_flat[index].set_xlabel("Recall")
        axes_flat[index].set_ylabel("Precision")
        axes_flat[index].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "test_precision_recall_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    axes_flat = axes.ravel()
    for index, target in enumerate(targets):
        frame = test_predictions[test_predictions["target"] == target]
        observed, predicted = calibration_curve(
            frame["actual"],
            frame["calibrated_probability"],
            n_bins=10,
            strategy="quantile",
        )
        axes_flat[index].plot(predicted, observed, marker="o")
        axes_flat[index].plot([0, 1], [0, 1], linestyle="--", color="gray")
        axes_flat[index].set_title(target)
        axes_flat[index].set_xlabel("Mean predicted probability")
        axes_flat[index].set_ylabel("Observed positive rate")
        axes_flat[index].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "test_calibration_curves.png", dpi=160)
    plt.close(fig)


def train_project(
    input_csv: Path,
    split_file: Path,
    config_path: Path,
    output_dir: Path,
    evaluation_dir: Path,
    docs_dir: Path,
    run_baselines: bool = True,
    run_shap: bool = True,
) -> ModelBundle:
    config = load_config(config_path)
    if not split_file.exists():
        raise FileNotFoundError(
            "Split file is missing. Run `python -m src.data.prepare_data` first."
        )

    raw = normalize_failure_labels(pd.read_csv(input_csv))
    assignments = pd.read_csv(split_file)
    if len(raw) != len(assignments):
        raise ValueError("Raw data and split assignment lengths differ.")
    if not np.array_equal(raw["UDI"].to_numpy(), assignments["UDI"].to_numpy()):
        raise ValueError("Raw data order does not match split assignment order.")

    train_positions = np.flatnonzero(assignments["split"].to_numpy() == "train")
    test_positions = np.flatnonzero(assignments["split"].to_numpy() == "test")
    features = build_features(raw)
    X_train = features.iloc[train_positions].reset_index(drop=True)
    X_test = features.iloc[test_positions].reset_index(drop=True)
    train_frame = raw.iloc[train_positions].reset_index(drop=True)
    test_frame = raw.iloc[test_positions].reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    final_sampling_dir = evaluation_dir / "final_sampling"
    final_sampling_dir.mkdir(parents=True, exist_ok=True)

    targets: dict[str, TargetModel] = {}
    artifacts: dict[str, dict[str, Any]] = {}
    for target_code, target in config["targets"].items():
        label_column = target["label"]
        target_model, artifact = train_one_target(
            target_code=target_code,
            label_column=label_column,
            target=target,
            config=config,
            X_train=X_train,
            y_train=train_frame[label_column],
            train_udi=train_frame["UDI"],
            X_test=X_test,
            y_test=test_frame[label_column],
            test_udi=test_frame["UDI"],
            final_sampling_dir=final_sampling_dir,
        )
        targets[target_code] = target_model
        artifacts[target_code] = artifact

    observed_ranges = {
        column: {
            "min": float(train_frame[column].min()),
            "max": float(train_frame[column].max()),
        }
        for column in [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ]
    }
    version = config["version"]
    created_at = utc_now()
    bundle = ModelBundle(
        version=version,
        created_at=created_at,
        random_seed=int(config["random_state"]),
        targets=targets,
        observed_ranges=observed_ranges,
        environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "shap": shap.__version__,
        },
        notes=[
            "RNF is not modeled because it is generated as a random failure.",
            "TWF is not modeled in v4 because its v3 precision was too low for deployment.",
            "Machine failure is normalized to the logical OR of all five mode labels before splitting.",
            "Mode models use training-fold-only uniform replication to 300 positives.",
            "Test data never participates in sampling, calibration, or threshold selection.",
            "Observed ranges come from the training split only.",
        ],
    )

    bundle_path = output_dir / "ai4i_maintenance_bundle.joblib"
    joblib.dump(bundle, bundle_path, compress=3)
    artifact_hash = sha256_file(bundle_path)

    metrics_rows = []
    candidate_rows = []
    test_predictions = pd.concat(
        [item["test_predictions"] for item in artifacts.values()],
        ignore_index=True,
    )
    oof_predictions = pd.concat(
        [item["oof_predictions"] for item in artifacts.values()],
        ignore_index=True,
    )
    for code, item in artifacts.items():
        metrics_rows.append(
            {
                "target": code,
                **item["test_metrics"],
                "selected_max_depth": (
                    "None"
                    if item["selected_max_depth"] == "None"
                    else int(item["selected_max_depth"])
                ),
                "oof_pr_auc_raw": item["oof_pr_auc_raw_selected"],
                "oof_best_f2": item["oof_best_f2"],
            }
        )
        for candidate in item["depth_candidates"]:
            candidate_rows.append(
                {
                    "target": code,
                    "max_depth": candidate["max_depth"],
                    "oof_pr_auc_raw": candidate["oof_pr_auc_raw"],
                }
            )

    metrics_frame = pd.DataFrame(metrics_rows)
    metrics_frame.to_csv(evaluation_dir / "model_metrics.csv", index=False)
    pd.DataFrame(candidate_rows).to_csv(
        evaluation_dir / "depth_cv_results.csv",
        index=False,
    )
    test_predictions.to_csv(
        evaluation_dir / "test_predictions.csv",
        index=False,
    )
    oof_predictions.to_csv(
        evaluation_dir / "oof_predictions.csv",
        index=False,
    )

    baseline_rows: list[dict[str, Any]] = []
    if run_baselines:
        print("Evaluating baseline models", flush=True)
        baseline_rows = evaluate_baselines(X_train, train_frame, config)
        pd.DataFrame(baseline_rows).to_csv(
            evaluation_dir / "baseline_cv_metrics.csv",
            index=False,
        )

    shap_rows: list[dict[str, Any]] = []
    if run_shap:
        shap_frame = compute_shap_importance(
            bundle,
            X_test,
            evaluation_dir / "shap_feature_importance.csv",
        )
        shap_rows = shap_frame.to_dict(orient="records")

    make_evaluation_plots(test_predictions, evaluation_dir)

    metadata = {
        "version": version,
        "created_at": created_at,
        "artifact": str(bundle_path).replace("\\", "/"),
        "artifact_sha256": artifact_hash,
        "random_seed": int(config["random_state"]),
        "feature_names": FEATURE_NAMES,
        "targets": {
            code: {
                "label_column": target.label_column,
                "threshold": target.threshold,
                "sampling": target.sampling,
                "metrics": target.metrics,
                "selected_max_depth": (
                    "None"
                    if artifacts[code]["selected_max_depth"] == "None"
                    else int(artifacts[code]["selected_max_depth"])
                ),
                "calibration_coefficient": artifacts[code][
                    "calibration_coefficient"
                ],
                "calibration_intercept": artifacts[code]["calibration_intercept"],
                "reliability": target.reliability,
                "oof_pr_auc_raw": target.oof_pr_auc_raw,
                "global_feature_importance": target.global_feature_importance,
            }
            for code, target in targets.items()
        },
        "observed_training_ranges": observed_ranges,
        "risk_level_policy": {
            "high": "probability >= overall threshold",
            "medium": "overall threshold / 2 <= probability < overall threshold",
            "low": "probability < overall threshold / 2",
        },
        "mode_confidence_policy": {
            "low": "oof_pr_auc_raw < 0.2",
            "medium": "0.2 <= oof_pr_auc_raw < 0.5",
            "high": "oof_pr_auc_raw >= 0.5",
        },
        "baseline_cv_metrics": baseline_rows,
        "shap_feature_importance": shap_rows,
        "environment": bundle.environment,
        "notes": bundle.notes,
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved model bundle to {bundle_path}", flush=True)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/ai4i_label_corrected.csv"),
    )
    parser.add_argument(
        "--split",
        type=Path,
        default=Path("data/processed/split_assignments.csv"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/models.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=Path("evaluation"),
    )
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-shap", action="store_true")
    args = parser.parse_args()
    train_project(
        input_csv=args.input,
        split_file=args.split,
        config_path=args.config,
        output_dir=args.output_dir,
        evaluation_dir=args.evaluation_dir,
        docs_dir=args.docs_dir,
        run_baselines=not args.skip_baselines,
        run_shap=not args.skip_shap,
    )


if __name__ == "__main__":
    main()
