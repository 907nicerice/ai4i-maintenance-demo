"""Deterministic feature engineering shared by training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import FEATURE_NAMES


REQUIRED_SOURCE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    missing = [
        column for column in REQUIRED_SOURCE_COLUMNS if column not in data.columns
    ]
    if missing:
        raise ValueError(f"Missing source columns for feature engineering: {missing}")

    air = data["Air temperature [K]"].astype(float)
    process = data["Process temperature [K]"].astype(float)
    speed = data["Rotational speed [rpm]"].astype(float)
    torque = data["Torque [Nm]"].astype(float)
    wear = data["Tool wear [min]"].astype(float)
    product_type = data["Type"].astype(str).str.upper()

    features = pd.DataFrame(
        {
            "air_temperature_k": air,
            "process_temperature_k": process,
            "rotational_speed_rpm": speed,
            "torque_nm": torque,
            "tool_wear_min": wear,
            "temperature_difference_k": process - air,
            "power_w": torque * speed * (2.0 * np.pi / 60.0),
            "wear_torque_product": wear * torque,
            "type_H": (product_type == "H").astype(np.int8),
            "type_L": (product_type == "L").astype(np.int8),
            "type_M": (product_type == "M").astype(np.int8),
        },
        index=data.index,
    )
    return features[FEATURE_NAMES]
