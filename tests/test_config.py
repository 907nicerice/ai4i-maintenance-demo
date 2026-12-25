import os

import pytest
import streamlit as st

from src.config import load_runtime_settings

KEYS = (
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL",
    "AI4I_MODE",
    "AI4I_ACCESS_CODE",
)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    current = {key: value for key, value in os.environ.items() if key not in KEYS}
    monkeypatch.setattr(os, "environ", current)


def _clear(monkeypatch):
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)


def test_streamlit_secrets_bridge(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(
        st,
        "secrets",
        {
            "DEEPSEEK_API_KEY": "value-from-secrets",
            "DEEPSEEK_BASE_URL": "https://example.test/v1",
            "DEEPSEEK_MODEL": "example-model",
            "AI4I_MODE": "deepseek-demo",
            "AI4I_ACCESS_CODE": "access-from-secrets",
        },
    )
    load_runtime_settings()
    assert os.environ["DEEPSEEK_API_KEY"] == "value-from-secrets"
    assert os.environ["DEEPSEEK_BASE_URL"] == "https://example.test/v1"
    assert os.environ["DEEPSEEK_MODEL"] == "example-model"
    assert os.environ["AI4I_MODE"] == "deepseek-demo"
    assert os.environ["AI4I_ACCESS_CODE"] == "access-from-secrets"


def test_environment_wins_over_secrets(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_MODEL", "already-set")
    monkeypatch.setattr(
        st,
        "secrets",
        {"DEEPSEEK_MODEL": "from-secrets", "DEEPSEEK_API_KEY": "value"},
    )
    load_runtime_settings()
    assert os.environ["DEEPSEEK_MODEL"] == "already-set"
    assert os.environ["DEEPSEEK_API_KEY"] == "value"


def test_defaults_without_secrets(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setattr(st, "secrets", {})
    load_runtime_settings()
    assert os.environ["DEEPSEEK_BASE_URL"] == "https://api.deepseek.com"
    assert os.environ["DEEPSEEK_MODEL"] == "deepseek-flash"
