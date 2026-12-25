"""Minimal DeepSeek API connectivity check.

Run from the project root after setting DEEPSEEK_API_KEY in the environment::

    .venv\\Scripts\\python.exe -m src.agent.check_api

The script prints only status information and never the API key. Exit code 0
means the key authenticated, the configured model responded, and the JSON
request format was accepted.
"""

from __future__ import annotations

import json
import sys

from .planner import Fault, probe


def main() -> int:
    try:
        result = probe()
    except Fault as exc:
        print("DeepSeek API check failed: " + str(exc))
        return 1

    print("base_url:", result["base_url"])
    print("endpoint:", result["endpoint"])
    print("model_configured:", result["model_configured"])
    print("model_returned:", result["model_returned"])
    print("models_http:", result["models_http"])
    print("balance_http:", result["balance_http"] or "(not checked)")
    print("models:", ", ".join(result["models"]) or "(not reported)")
    print("chat_response:", json.dumps(result["chat_response"], ensure_ascii=False))
    print("usage:", json.dumps(result["usage"], ensure_ascii=False))
    print("elapsed_ms:", result["elapsed_ms"])
    print("OK: DeepSeek authentication and JSON chat completion succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
