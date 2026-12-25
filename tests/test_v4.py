import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.agent.samples import samples
from src.agent.tools import ROOT, Tools


def test_v4_matches_frozen_predictions():
    expected = json.loads(Path(__file__).with_name("v4_predictions.json").read_text())
    tools = Tools(use_v4=True)
    for uid, targets in expected.items():
        output = tools.predict_maintenance_risk(**samples()[int(uid)])
        assert output["model_version"] == "ai4i-rf-v4"
        actual = {m["code"]: m for m in output["modes"]}
        actual["overall"] = output["overall"]
        assert actual.keys() == targets.keys()
        for name, (probability, alert) in targets.items():
            assert actual[name]["probability"] == pytest.approx(
                probability, rel=1e-8, abs=1e-30
            )
            assert actual[name]["alert"] is alert


def test_v4_page(monkeypatch, tmp_path):
    monkeypatch.delenv("AI4I_MODE", raising=False)
    monkeypatch.setattr("src.agent.graph.ROOT", tmp_path)
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=120).run()
    next(b for b in app.button if b.label == "运行分析").click().run()
    assert not app.exception and not app.error
    assert app.metric[0].value == "67.67%"
    assert app.metric[1].value == "OSF"
    assert app.metric[2].value == "P2 · 63.17"
    assert "TWF" in app.text[0].value and "未部署" in app.text[0].value
