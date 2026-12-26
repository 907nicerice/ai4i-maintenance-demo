"""Streamlit Community Cloud entry point.

When deploying, set the main file path to ``streamlit_app.py``. Locally the
same wrapper works. It bridges Cloud
Secrets into process environment variables before the app is imported.
"""

import os
import runpy

from src.config import load_runtime_settings

load_runtime_settings()

# Preserve the configuration of the existing cloud deployment during migration.
if os.getenv("AI4I_MODE") == "deepseek-demo":
    os.environ["AI4I_MODE"] = "live"

runpy.run_module("app.main", run_name="__main__")
