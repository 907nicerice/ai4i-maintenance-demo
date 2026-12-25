"""AI4I 预测性维护智能体项目配置。

所有路径、特征顺序、阈值和优先级规则集中在这里，避免在提示词或页面中散落魔法数字。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
KB_DIR = ROOT / "knowledge_base"
EVAL_DIR = ROOT / "evaluation"
DOCS_DIR = ROOT / "docs"
LOGS_DIR = ROOT / "logs"

RAW_CSV = DATA_DIR / "ai4i2020.csv"
MODEL_PACKAGE = MODELS_DIR / "ai4i_maintenance_bundle.joblib"
MODEL_METADATA = MODELS_DIR / "model_metadata.json"
MODEL_EVAL = MODELS_DIR / "model_eval.json"
MODEL_VERSION = "ai4i-rf-v4"

# 目标：Machine failure 为总体标签，三个部署模式分别建模；
# TWF 因精确率过低不部署，RNF 为随机故障不建模。
TARGETS = ["Machine failure", "HDF", "PWF", "OSF"]
MODE_CODES = ["HDF", "PWF", "OSF"]
DISABLED_MODES = ["TWF"]
UNPREDICTABLE_MODES = ["RNF"]

# 特征顺序在训练、保存、推理和测试中必须完全一致。
FEATURE_NAMES = [
    "Type_L",
    "Type_M",
    "Type_H",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_diff_k",
    "power_w",
    "wear_torque",
]

FEATURE_LABELS_ZH = {
    "Type_L": "产品类型 L",
    "Type_M": "产品类型 M",
    "Type_H": "产品类型 H",
    "air_temperature_k": "空气温度",
    "process_temperature_k": "工艺温度",
    "rotational_speed_rpm": "转速",
    "torque_nm": "扭矩",
    "tool_wear_min": "刀具磨损",
    "temp_diff_k": "温差",
    "power_w": "功率",
    "wear_torque": "磨损扭矩乘积",
}

# 输入字段的中文标签与单位（用于页面、日志和回答）。
INPUT_LABELS_ZH = {
    "type": "产品类型",
    "air_temperature_k": "空气温度",
    "process_temperature_k": "工艺温度",
    "rotational_speed_rpm": "转速",
    "torque_nm": "扭矩",
    "tool_wear_min": "刀具磨损",
    "asset_criticality": "设备重要度",
    "downtime_hours": "预计停机",
    "repair_cost": "维修费用",
}

# 物理合理性检查范围（超出则拒绝，不调用模型）。
PHYSICAL_LIMITS = {
    "air_temperature_k": (200.0, 400.0),
    "process_temperature_k": (200.0, 450.0),
    "rotational_speed_rpm": (1.0, 20000.0),
    "torque_nm": (0.0, 1000.0),
    "tool_wear_min": (0.0, 100000.0),
    "asset_criticality": (1.0, 5.0),
    "downtime_hours": (0.0, 8760.0),
    "repair_cost": (0.0, 1.0e9),
}

# 维护优先级：公开、可解释的课程演示规则（不是行业标准）。
PRIORITY_CONFIG = {
    "weights": {
        "failure_probability": 0.50,
        "asset_criticality": 0.20,
        "downtime_hours": 0.20,
        "repair_cost": 0.10,
    },
    "downtime_cap_hours": 24.0,
    "repair_cost_cap": 20000.0,
    "criticality_min": 1.0,
    "criticality_max": 5.0,
    "levels": {"P1": 70.0, "P2": 40.0},
}

# 允许的工具白名单与单次任务最大工具步骤数。
TOOL_WHITELIST = [
    "predict_maintenance_risk",
    "search_maintenance_sop",
    "calculate_maintenance_priority",
]
MAX_TOOL_STEPS = 4

# 风险等级边界在阈值冻结后写入模型元数据；这里只作为默认值，推理时优先读元数据。
DEFAULT_RISK_BOUNDS = {"medium": 0.20, "high": 0.50}

# 大模型配置（只从环境变量读取，不写入代码）。
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")
LLM_API_KEY_ENV = "DEEPSEEK_API_KEY"

# 训练/划分随机种子。
RANDOM_STATE = 42
TEST_SIZE = 0.2


TOP_LEVEL_KEYS = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL",
    "AI4I_MODE",
    "AI4I_ACCESS_CODE",
)
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"


def _copy(key: str, value) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        value = "true" if value else "false"
    text = str(value).strip()
    if not text:
        return
    if not os.environ.get(key):
        os.environ[key] = text


def load_runtime_settings() -> None:
    """Bridge st.secrets (if available) into env and apply safe defaults."""
    try:
        import streamlit as st

        secrets = st.secrets
    except Exception:  # noqa: BLE001 - outside Streamlit or no secrets.toml
        secrets = None

    if secrets is not None:
        for key in TOP_LEVEL_KEYS:
            try:
                _copy(key, secrets.get(key))
            except Exception:  # noqa: BLE001 - malformed/absent secrets must not break startup
                continue
        # Optional nested form: [deepseek]
        # api_key = "..." / base_url = "..." / model = "..." / access_code = "..."
        try:
            nested = secrets.get("deepseek")
        except Exception:  # noqa: BLE001
            nested = None
        if isinstance(nested, dict):
            for source, target in (
                ("api_key", "DEEPSEEK_API_KEY"),
                ("base_url", "DEEPSEEK_BASE_URL"),
                ("model", "DEEPSEEK_MODEL"),
                ("access_code", "AI4I_ACCESS_CODE"),
                ("mode", "AI4I_MODE"),
            ):
                try:
                    _copy(target, nested.get(source))
                except Exception:  # noqa: BLE001
                    continue

    if not os.environ.get("DEEPSEEK_BASE_URL"):
        os.environ["DEEPSEEK_BASE_URL"] = DEFAULT_BASE_URL
    if not os.environ.get("DEEPSEEK_MODEL"):
        os.environ["DEEPSEEK_MODEL"] = DEFAULT_MODEL
