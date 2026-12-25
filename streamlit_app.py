"""Cloud entry point."""
import os
import runpy

import streamlit as st

if os.getenv("AI4I_MODE") in ("live", "deepseek-demo"):
    if not os.getenv("AI4I_ACCESS_CODE"):
        st.error("请先在 Streamlit Secrets 中设置独立的 AI4I_ACCESS_CODE。")
        st.stop()

runpy.run_module('app.main', run_name='__main__')
