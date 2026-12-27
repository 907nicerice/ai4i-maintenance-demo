from streamlit.testing.v1 import AppTest

from src.agent.tools import ROOT


def test_page(monkeypatch, tmp_path):
    monkeypatch.setenv("AI4I_MODE", "mock")
    monkeypatch.setattr("src.agent.graph.ROOT", tmp_path)
    app = AppTest.from_file(str(ROOT / "app/main.py"), default_timeout=30).run()
    assert not app.exception
    next(b for b in app.button if b.label == "运行分析").click().run()
    assert not app.exception and app.metric[2].value.startswith("P1")
    next(b for b in app.button if b.label.startswith("追问上次结果")).click().run()
    result = app.session_state["last"]
    assert not result["error"]
    assert [step["tool"] for step in result["steps"]] == ["search_maintenance_sop"]
    assert result["results"]["predict_maintenance_risk"]["predicted_modes"] == ["OSF"]
    app.radio[0].set_value("CSV 样本").run()
    next(b for b in app.button if b.label == "运行分析").click().run()
    assert not app.exception and app.metric[0].value == "6.00%"
