import json

import httpx
import pytest

from src.agent.planner import Fault, compose


def evidence():
    return {
        "question": "测试",
        "fields": {},
        "risk": {
            "model_version": "ai4i-rf-v3",
            "explanation_method": "shap",
            "overall": {
                "probability": 0.7,
                "alert": True,
                "risk_level": "high",
                "top_factors": ["扭矩"],
                "threshold": 0.3,
            },
            "modes": [
                {
                    "code": code,
                    "probability": probability,
                    "alert": code == "OSF",
                    "risk_level": "low",
                    "top_factors": [],
                    "confidence": "low" if code == "TWF" else "high",
                }
                for code, probability in [
                    ("TWF", 0.1),
                    ("HDF", 0.01),
                    ("PWF", 0.01),
                    ("OSF", 0.8),
                ]
            ],
            "predicted_modes": ["OSF"],
            "warnings": [],
        },
        "outside_training_range": [],
        "cards": [
            {
                "id": "X-1",
                "title": "检查卡",
                "mode": "TWF",
                "excerpt": "核对刀具更换记录。",
                "source": "测试",
                "scope": "测试",
            }
        ],
        "priority": {
            "score": 42.0,
            "level": "P2",
            "contributions": {
                "failure_probability": 28.0,
                "asset_criticality": 10.0,
                "downtime_hours": 2.0,
                "repair_cost": 2.0,
            },
        },
        "mode_names": {
            "TWF": "刀具磨损",
            "HDF": "散热",
            "PWF": "功率",
            "OSF": "过载",
        },
        "required": {
            "risk": True,
            "checks": True,
            "knowledge_base_empty": False,
            "priority": True,
        },
    }


def valid_answer():
    return {
        "summary": "总体故障概率 70.00%，维护优先级 P2（42.00 分），建议尽快检查。",
        "risk": "总体故障概率 70.00%；TWF 10.00%（低置信度）；OSF 80.00%。",
        "checks_intro": "请核对以下知识库检查卡。",
        "checks_order": ["X-1"],
        "priority": "维护优先级 P2，得分 42.00，建议尽快处理。",
    }


def fake_http(monkeypatch, answers):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    calls = []

    def post(url, headers, json, timeout):
        import json as codec

        index = min(len(calls), len(answers) - 1)
        calls.append(url)
        answer = answers[index]
        return httpx.Response(
            200,
            json={
                "model": "DeepSeek-V4.1-Flash",
                "choices": [
                    {
                        "message": {
                            "content": codec.dumps(answer, ensure_ascii=False)
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    return calls


def test_valid_evidence_composition(monkeypatch):
    calls = fake_http(monkeypatch, [valid_answer()])
    text = compose({}, True, lambda raw: None, evidence=evidence())
    assert len(calls) == 1
    assert "70.00%" in text
    assert "42.00" in text
    assert "核对刀具更换记录" in text
    assert "[X-1]" in text


@pytest.mark.parametrize(
    "field,value",
    [
        ("priority", "维护优先级 P2，得分 42.0，建议尽快处理。"),
        ("risk", "总体故障概率 71.00%；TWF 10.00%；OSF 80.00%。"),
        ("checks_order", []),
    ],
)
def test_unverified_answer_is_rejected(monkeypatch, field, value):
    bad = valid_answer()
    bad[field] = value
    calls = fake_http(monkeypatch, [bad, bad])
    with pytest.raises(Fault, match="UNVERIFIED_ANSWER"):
        compose({}, True, lambda raw: None, evidence=evidence())
    assert len(calls) == 2


def test_composition_repairs_first_invalid_answer(monkeypatch):
    bad = valid_answer()
    bad["checks_order"] = []
    calls = fake_http(monkeypatch, [bad, valid_answer()])
    text = compose({}, True, lambda raw: None, evidence=evidence())
    assert len(calls) == 2
    assert "维护优先级 P2，得分 42.00" in text
