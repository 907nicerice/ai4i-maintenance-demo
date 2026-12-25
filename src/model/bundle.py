"""Serializable prediction bundle used by the agent's prediction tool."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.schema import (
    CANONICAL_INPUT_KEYS,
    FEATURE_DISPLAY_NAMES,
    FEATURE_NAMES,
    MODE_CODES,
)
from src.model.features import build_features
from src.model.metrics import apply_platt_calibrator


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    aliases = {
        "Type": "type",
        "Air temperature [K]": "air_temperature_k",
        "Process temperature [K]": "process_temperature_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min",
    }
    normalized = {aliases.get(key, key): value for key, value in record.items()}
    missing = [key for key in CANONICAL_INPUT_KEYS if key not in normalized]
    if missing:
        raise ValueError(f"Missing required input fields: {missing}")

    output: dict[str, Any] = {}
    product_type = str(normalized["type"]).upper()
    if product_type not in {"L", "M", "H"}:
        raise ValueError("type must be one of L, M, H.")
    output["type"] = product_type
    for key in CANONICAL_INPUT_KEYS[1:]:
        value = float(normalized[key])
        if not np.isfinite(value):
            raise ValueError(f"{key} must be finite.")
        output[key] = value

    if output["air_temperature_k"] <= 0 or output["process_temperature_k"] <= 0:
        raise ValueError("Temperatures must be positive Kelvin values.")
    if output["rotational_speed_rpm"] <= 0:
        raise ValueError("rotational_speed_rpm must be positive.")
    if output["torque_nm"] < 0:
        raise ValueError("torque_nm must be non-negative.")
    if output["tool_wear_min"] < 0:
        raise ValueError("tool_wear_min must be non-negative.")
    return output


def record_to_source_frame(record: dict[str, Any]) -> pd.DataFrame:
    normalized = normalize_record(record)
    return pd.DataFrame(
        [
            {
                "Type": normalized["type"],
                "Air temperature [K]": normalized["air_temperature_k"],
                "Process temperature [K]": normalized["process_temperature_k"],
                "Rotational speed [rpm]": normalized["rotational_speed_rpm"],
                "Torque [Nm]": normalized["torque_nm"],
                "Tool wear [min]": normalized["tool_wear_min"],
            }
        ]
    )


def _positive_shap_vector(values: Any) -> np.ndarray:
    if isinstance(values, list):
        if len(values) != 2:
            raise ValueError("Expected a binary SHAP output.")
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
    if array.ndim == 2:
        array = array[0]
    if array.ndim != 1 or array.size != len(FEATURE_NAMES):
        raise ValueError(f"Unexpected SHAP vector shape: {array.shape}")
    return array.astype(float)


@dataclass
class TargetModel:
    code: str
    label_column: str
    estimator: Any
    calibrator: Any
    threshold: float
    sampling: dict[str, Any]
    metrics: dict[str, Any]
    global_feature_importance: list[dict[str, Any]]
    reliability: str
    oof_pr_auc_raw: float


class ModelBundle:
    def __init__(
        self,
        version: str,
        created_at: str,
        random_seed: int,
        targets: dict[str, TargetModel],
        observed_ranges: dict[str, dict[str, float]],
        environment: dict[str, str],
        notes: list[str],
    ) -> None:
        self.version = version
        self.created_at = created_at
        self.random_seed = random_seed
        self.targets = targets
        self.observed_ranges = observed_ranges
        self.environment = environment
        self.notes = notes
        self._explainer_cache: dict[str, Any] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_explainer_cache"] = {}
        return state

    def _local_shap(
        self,
        target_code: str,
        features: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        import shap

        if target_code not in self._explainer_cache:
            self._explainer_cache[target_code] = shap.TreeExplainer(
                self.targets[target_code].estimator
            )
        explainer = self._explainer_cache[target_code]
        values = explainer.shap_values(features, check_additivity=False)
        vector = _positive_shap_vector(values)
        order = np.argsort(np.abs(vector))[::-1][:3]
        return [
            {
                "feature": FEATURE_NAMES[int(index)],
                "display_name": FEATURE_DISPLAY_NAMES[FEATURE_NAMES[int(index)]],
                "value": float(features.iloc[0, int(index)]),
                "shap_value": float(vector[int(index)]),
                "direction": "increases_risk" if vector[int(index)] >= 0 else "decreases_risk",
            }
            for index in order
        ]

    def _fallback_importance(
        self,
        target_code: str,
    ) -> list[dict[str, Any]]:
        return [
            {
                **item,
                "shap_value": None,
                "direction": "global_importance_only",
            }
            for item in self.targets[target_code].global_feature_importance[:3]
        ]

    def predict_record(
        self,
        record: dict[str, Any],
        explain: bool = True,
    ) -> dict[str, Any]:
        normalized = normalize_record(record)
        source = record_to_source_frame(normalized)
        features = build_features(source)

        warnings: list[str] = []
        for key, source_column in {
            "air_temperature_k": "Air temperature [K]",
            "process_temperature_k": "Process temperature [K]",
            "rotational_speed_rpm": "Rotational speed [rpm]",
            "torque_nm": "Torque [Nm]",
            "tool_wear_min": "Tool wear [min]",
        }.items():
            bounds = self.observed_ranges[source_column]
            value = normalized[key]
            if value < bounds["min"] or value > bounds["max"]:
                warnings.append(
                    f"{key}={value} is outside training range "
                    f"[{bounds['min']}, {bounds['max']}]."
                )

        target_outputs: dict[str, dict[str, Any]] = {}
        for code, target in self.targets.items():
            raw_probability = float(
                target.estimator.predict_proba(features)[:, 1][0]
            )
            probability = float(
                apply_platt_calibrator(
                    target.calibrator,
                    np.array([raw_probability]),
                )[0]
            )
            target_outputs[code] = {
                "probability": probability,
                "raw_probability": raw_probability,
                "alert": probability >= target.threshold,
            }

        overall_target = self.targets["overall"]
        overall_probability = target_outputs["overall"]["probability"]
        if overall_probability >= overall_target.threshold:
            risk_level = "high"
        elif overall_probability >= overall_target.threshold / 2:
            risk_level = "medium"
        else:
            risk_level = "low"

        modes = [
            {
                "code": code,
                "probability": target_outputs[code]["probability"],
                "alert": target_outputs[code]["alert"],
                "confidence": self.targets[code].reliability,
                "priority_eligible": self.targets[code].reliability != "low",
            }
            for code in MODE_CODES
        ]
        predicted_modes = [item["code"] for item in modes if item["alert"]]

        explanation_method = "disabled"
        top_factors: list[dict[str, Any]] = []
        mode_top_factors: dict[str, list[dict[str, Any]]] = {}
        if explain:
            try:
                top_factors = self._local_shap("overall", features)
                explanation_method = "local_shap"
                for code in predicted_modes:
                    mode_top_factors[code] = self._local_shap(code, features)
            except Exception:
                explanation_method = "global_importance_fallback"
                top_factors = self._fallback_importance("overall")
                mode_top_factors = {
                    code: self._fallback_importance(code) for code in predicted_modes
                }

        return {
            "model_version": self.version,
            "overall": {
                "probability": overall_probability,
                "alert": target_outputs["overall"]["alert"],
                "risk_level": risk_level,
                "threshold": overall_target.threshold,
            },
            "modes": modes,
            "predicted_modes": predicted_modes,
            "low_confidence_modes": [
                code
                for code in MODE_CODES
                if self.targets[code].reliability == "low"
            ],
            "disabled_modes": ["TWF"],
            "unpredictable_modes": ["RNF"],
            "top_factors": top_factors,
            "mode_top_factors": mode_top_factors,
            "explanation_method": explanation_method,
            "warnings": warnings,
            "input": normalized,
        }


def load_bundle(path: str | Path) -> ModelBundle:
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise TypeError("The artifact is not a ModelBundle.")
    # The v3 bundle was trained with scikit-learn 1.9.x, where
    # LogisticRegression no longer stores ``multi_class``. Older runtime
    # versions still read that attribute in predict_proba. Restoring the
    # historical default keeps the frozen artifact usable without retraining.
    for target in bundle.targets.values():
        calibrator = getattr(target, "calibrator", None)
        if calibrator is not None and not hasattr(calibrator, "multi_class"):
            calibrator.multi_class = "ovr"
    return bundle
