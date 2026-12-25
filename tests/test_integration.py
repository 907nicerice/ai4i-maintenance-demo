import json
from types import SimpleNamespace

import httpx
import pytest

from src.agent import tools
from src.agent.graph import Agent
from src.agent.samples import samples


def test_live_contract(tmp_path, monkeypatch):
    # Offline contract test. No request leaves the process.
    ranges = tools.Tools().ranges

    def predict(fields):
        assert fields == samples()[1]
        return dict(
            tools.mock_predict(tools.Device(**fields)), model_version="contract-test"
        )

    bridge = SimpleNamespace(predict=predict, RANGES=ranges)
    monkeypatch.setattr(tools, "import_module", lambda name: bridge)
    folder = tmp_path / "knowledge_base"
    folder.mkdir()
    (folder / "cards.json").write_bytes(
        (tools.ROOT / "fixtures/cards.json").read_bytes()
    )
    monkeypatch.setattr(tools, "ROOT", tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")

    def post(url, headers, json, timeout):
        assert json["temperature"] == 0
        import json as codec

        data = codec.loads(json["messages"][1]["content"])
        answer = (
            {"tools": [tools.PRED, tools.SEARCH, tools.SCORE]}
            if "text" in data
            else {"summary": "建议按 P3 安排维护。", "risk": f"总体故障概率为 {data['risk']['overall']['probability']:.2%}。", "checks_intro": "请核对以下检查卡。", "checks_order": [c["id"] for c in data["cards"]], "priority": f"优先级 P3，得分 {data['priority']['score']:.2f}。"}
        )
        return httpx.Response(
            200,
            json={
                "model": "offline-contract",
                "choices": [{"message": {"content": codec.dumps(answer)}}],
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    agent = Agent(live=True, directory=tmp_path)
    result = agent.ask(
        "综合分析",
        "test",
        dict(samples()[1], asset_criticality=2, downtime_hours=3.0, repair_cost=100.0),
    )
    assert not result["error"]
    assert result["results"][tools.PRED]["model_version"] == "contract-test"
    assert "DEMO-5" in result["answer"]
    records = [
        json.loads(line)
        for line in (agent.directory / "responses.jsonl").read_text("utf8").splitlines()
    ]
    assert len(records) == 2 and records[0]["response"]["model"] == "offline-contract"


@pytest.mark.parametrize("mutate", ["missing", "bad_probability", "duplicate"])
def test_reject_bad_bundle(mutate):
    obj = tools.Tools()
    raw = tools.mock_predict(tools.Device(**samples()[1]))
    raw["model_version"] = "test"
    if mutate == "missing":
        raw["modes"].pop()
    if mutate == "bad_probability":
        raw["overall"]["probability"] = 2
    if mutate == "duplicate":
        raw["modes"][1]["code"] = "HDF"
    obj.live = True
    obj.model = SimpleNamespace(predict=lambda fields: raw)
    with pytest.raises(ValueError):
        obj.predict_maintenance_risk(**samples()[1])
