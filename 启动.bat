@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3.12 -m venv .venv || goto fail
)
if not exist .venv\Lib\site-packages\shap\__init__.py (
    .venv\Scripts\python -m ensurepip || goto fail
    .venv\Scripts\python -m pip install -r requirements.txt || goto fail
)
.venv\Scripts\python -m streamlit run app/main.py --server.address localhost
exit /b
:fail
pause
