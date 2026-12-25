import json
from types import SimpleNamespace

import httpx
import pytest

from src.agent import tools
from src.agent.graph import Agent
from src.agent.samples import samples


def test_demo_auth_error(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-private-value")
    calls = []

    def reject(url, **kwargs):
        calls.append(url)
        return httpx.Response(401)

    monkeypatch.setattr(httpx, "post", reject)
    agent = Agent(demo_llm=True, directory=tmp_path)
    result = agent.ask("综合分析", "auth-test", samples()[1])
    assert result["error"] == "HTTP_401" and not result["results"]
    assert len(calls) == 1
    assert "fake-private-value" not in (agent.directory / "events.jsonl").read_text(
        "utf8"
    )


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
        assert json["thinking"] == {"type": "disabled"}
        assert json["reasoning_effort"] == "none"
        import json as codec

        data = codec.loads(json["messages"][1]["content"])
        if "text" in data:
            answer = {"tools": [tools.PRED, tools.SEARCH, tools.SCORE]}
        else:
            risk = data["risk"]
            priority = data["priority"]
            cards = data["cards"]
            required = data["required"]
            risk_bits = [f"总体故障概率 {risk['overall']['probability']:.2%}"]
            for mode in risk["modes"]:
                if mode["code"] in set(risk["predicted_modes"]) | {
                    item["code"]
                    for item in risk["modes"]
                    if item.get("confidence") == "low"
                }:
                    risk_bits.append(
                        f"{mode['code']} {mode['probability']:.2%}"
                    )
            answer = {
                "summary": (
                    f"维护优先级 {priority['level']}，得分 {priority['score']:.2f}。"
                    if required["priority"]
                    else "已生成检查建议。"
                ),
                "risk": "；".join(risk_bits) + "。",
                "checks_intro": "请按以下知识库检查卡逐项核对。"
                if required["checks"]
                else "",
                "checks_order": [card["id"] for card in cards],
                "priority": (
                    f"建议按 {priority['level']} 安排处理，得分 {priority['score']:.2f}。"
                    if required["priority"]
                    else ""
                ),
            }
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
    assert "DeepSeek" not in result["answer"]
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
        raw["modes"][0]["code"] = "HDF"
    obj.live = True
    obj.model = SimpleNamespace(predict=lambda fields: raw)
    with pytest.raises(ValueError):
        obj.predict_maintenance_risk(**samples()[1])
