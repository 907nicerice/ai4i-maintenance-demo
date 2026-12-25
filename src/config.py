"""Runtime settings shared by local and Streamlit Cloud entry points.

Streamlit Community Cloud exposes secrets through ``st.secrets``. Top-level
values are normally injected as environment variables as well, but older
Streamlit releases did not do that consistently. This module copies known
top-level (or ``[deepseek]`` nested) values into the process environment so
the rest of the project can keep using environment variables. Values are
never logged.
"""

from __future__ import annotations

import os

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
