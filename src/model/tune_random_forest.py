"""Training-only random-forest experiments for one binary target."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from src.data.prepare_data import normalize_failure_labels
from src.model.features import build_features
from src.model.sampling import uniform_oversample_indices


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
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument("--target", default="HDF")
    args = parser.parse_args()
    output_path = (
        args.output
        if args.output is not None
        else Path(f"evaluation/{args.target.lower()}_rf_experiments.csv")
    )

    raw = normalize_failure_labels(pd.read_csv(args.input))
    assignments = pd.read_csv(args.split)
    train_positions = np.flatnonzero(assignments["split"].to_numpy() == "train")
    train = raw.iloc[train_positions].reset_index(drop=True)
    X = build_features(train)
    label = "Machine failure" if args.target == "overall" else args.target
    y = train[label].to_numpy(dtype=int)
    use_oversampling = args.target != "overall"
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows: list[dict[str, Any]] = []
    for max_depth, max_features, class_weight in itertools.product(
        [8, None],
        ["sqrt", 0.5],
        [None, "balanced_subsample", "balanced"],
    ):
        oof = np.full(len(y), np.nan, dtype=float)
        for fold, (fit_positions, validation_positions) in enumerate(
            splitter.split(X, y),
            start=1,
        ):
            y_fit = y[fit_positions]
            if use_oversampling:
                sampled = uniform_oversample_indices(
                    y_fit,
                    target_positive=300,
                    random_state=42 + fold,
                )
                selected = sampled.selected_indices
            else:
                selected = np.arange(len(y_fit), dtype=int)
            estimator = RandomForestClassifier(
                n_estimators=500,
                max_depth=max_depth,
                min_samples_leaf=10,
                max_features=max_features,
                class_weight=class_weight,
                random_state=42,
                n_jobs=-1,
            )
            estimator.fit(
                X.iloc[fit_positions].iloc[selected],
                y_fit[selected],
            )
            oof[validation_positions] = estimator.predict_proba(
                X.iloc[validation_positions]
            )[:, 1]
        rows.append(
            {
                "max_depth": "None" if max_depth is None else max_depth,
                "max_features": str(max_features),
                "class_weight": str(class_weight),
                "oof_pr_auc_raw": float(average_precision_score(y, oof)),
            }
        )
        print(rows[-1], flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(
        "oof_pr_auc_raw",
        ascending=False,
    ).to_csv(output_path, index=False)
    print(json.dumps(rows[-1], indent=2))


if __name__ == "__main__":
    main()
