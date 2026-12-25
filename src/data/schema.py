"""Shared dataset and feature definitions."""

from __future__ import annotations

RAW_FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

NUMERIC_SOURCE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

FAILURE_COLUMNS = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]

# The split still stratifies on all five labels so the v4 test set remains
# comparable with v3.  TWF is not a v4 model target.
MODEL_LABEL_COLUMNS = ["Machine failure", "TWF", "HDF", "PWF", "OSF"]

TARGET_CODES = {
    "overall": "Machine failure",
    "HDF": "HDF",
    "PWF": "PWF",
    "OSF": "OSF",
}

MODE_CODES = ["HDF", "PWF", "OSF"]

FEATURE_NAMES = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temperature_difference_k",
    "power_w",
    "wear_torque_product",
    "type_H",
    "type_L",
    "type_M",
]

FEATURE_DISPLAY_NAMES = {
    "air_temperature_k": "空气温度",
    "process_temperature_k": "工艺温度",
    "rotational_speed_rpm": "旋转速度",
    "torque_nm": "扭矩",
    "tool_wear_min": "刀具磨损",
    "temperature_difference_k": "温差",
    "power_w": "功率",
    "wear_torque_product": "磨损扭矩乘积",
    "type_H": "产品类型 H",
    "type_L": "产品类型 L",
    "type_M": "产品类型 M",
}

CANONICAL_INPUT_KEYS = [
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

OBSERVED_RANGE_COLUMNS = {
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}
