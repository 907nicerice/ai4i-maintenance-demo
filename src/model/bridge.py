"""Adapt A's frozen v4 inference output to the maintenance tool."""

import hashlib
import json
from pathlib import Path
from threading import Lock

from src.data.schema import OBSERVED_RANGE_COLUMNS
from src.model.bundle import load_bundle

ROOT = Path(__file__).resolve().parents[2]
metadata = json.loads((ROOT / "models/model_metadata.json").read_text("utf8"))
artifact = ROOT / "models/ai4i_maintenance_bundle.joblib"
if hashlib.sha256(artifact.read_bytes()).hexdigest() != metadata["artifact_sha256"]:
    raise ValueError("模型包校验失败")
bundle = load_bundle(artifact)
if bundle.version != metadata["version"]:
    raise ValueError("模型版本与元数据不一致")

RANGES = {
    field: (
        bundle.observed_ranges[column]["min"],
        bundle.observed_ranges[column]["max"],
    )
    for field, column in OBSERVED_RANGE_COLUMNS.items()
}
_lock = Lock()


def factor_names(items):
    names = []
    for item in items[:3]:
        name = item["display_name"]
        if item["feature"].startswith("type_") and "value" in item:
            name += "（是）" if item["value"] else "（否）"
        names.append(name)
    return names


def predict(device):
    # A's SHAP explainers share a lazy cache.
    with _lock:
        raw = bundle.predict_record(device, explain=True)
    modes = []
    for mode in raw["modes"]:
        code = mode["code"]
        threshold = float(bundle.targets[code].threshold)
        level = "high" if mode["alert"] else "low"
        if not mode["alert"] and mode["probability"] >= threshold / 2:
            level = "medium"
        modes.append(
            {
                **mode,
                "threshold": threshold,
                "risk_level": level,
                "top_factors": factor_names(raw["mode_top_factors"].get(code, [])),
            }
        )
    return {
        "model_version": raw["model_version"],
        "overall": {**raw["overall"], "top_factors": factor_names(raw["top_factors"])},
        "modes": modes,
        "disabled_modes": raw.get("disabled_modes", ["TWF"]),
        "warnings": raw["warnings"],
        "explanation_method": raw["explanation_method"],
    }
