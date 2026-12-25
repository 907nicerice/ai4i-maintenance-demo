import json
import math
import re
from importlib import import_module
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
PRED = "predict_maintenance_risk"
SEARCH = "search_maintenance_sop"
SCORE = "calculate_maintenance_priority"
CODES = ["HDF", "PWF", "OSF"]
NAMES = dict(zip(CODES, ["散热", "功率", "过载"]))
LABELS = dict(
    zip(
        [
            "type",
            "air_temperature_k",
            "process_temperature_k",
            "rotational_speed_rpm",
            "torque_nm",
            "tool_wear_min",
            "failure_probability",
            "asset_criticality",
            "downtime_hours",
            "repair_cost",
        ],
        [
            "产品类型",
            "空气温度 (K)",
            "工艺温度 (K)",
            "转速 (rpm)",
            "扭矩 (N·m)",
            "刀具磨损 (min)",
            "故障概率 (0–1)",
            "设备重要度 (1–5)",
            "停机时间 (h)",
            "维修费用 (元)",
        ],
    )
)
RULE = json.loads((ROOT / "priority.json").read_text("utf8"))


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True
    )


class Device(Record):
    type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(gt=0)
    process_temperature_k: float = Field(gt=0)
    rotational_speed_rpm: int = Field(gt=0)
    torque_nm: float = Field(ge=0)
    tool_wear_min: int = Field(ge=0)


class Risk(Record):
    threshold: float | None = Field(default=None, ge=0, le=1)
    probability: float = Field(ge=0, le=1)
    alert: bool
    risk_level: Literal["low", "medium", "high"]
    top_factors: list[str] = Field(max_length=3)


class Mode(Risk):
    confidence: Literal["low", "medium", "high"] | None = None
    priority_eligible: bool | None = None
    code: Literal["HDF", "PWF", "OSF"]


class Prediction(Record):
    explanation_method: str = "mock"
    warnings: list[str] = Field(default_factory=list)
    overall: Risk
    modes: list[Mode]
    model_version: str = Field(min_length=1)
    disabled_modes: list[Literal["TWF"]] = []

    @model_validator(mode="after")
    def complete(self):
        if sorted(m.code for m in self.modes) != sorted(CODES):
            raise ValueError("缺少或重复故障模式")
        return self


class Query(Record):
    query: str = Field(min_length=1, max_length=500)
    modes: list[Literal["HDF", "PWF", "OSF"]] = []
    top_factors: list[str] = []


class Card(Record):
    model_config = ConfigDict(str_min_length=1)
    id: str
    title: str
    mode: Literal["TWF", "HDF", "PWF", "OSF", "GENERAL"]
    excerpt: str
    source: str
    scope: str


class Costs(Record):
    failure_probability: float = Field(ge=0, le=1)
    asset_criticality: int = Field(ge=1, le=5)
    downtime_hours: float = Field(ge=0)
    repair_cost: float = Field(ge=0)


class PredictionResult(Prediction):
    predicted_modes: list[str]
    unpredictable_modes: list[Literal["RNF"]]
    top_factors: list[str]


class Priority(Record):
    score: float = Field(ge=0, le=100)
    level: Literal["P1", "P2", "P3"]
    contributions: dict[str, float]


OUTPUTS = {
    PRED: TypeAdapter(PredictionResult),
    SEARCH: TypeAdapter(list[Card]),
    SCORE: TypeAdapter(Priority),
}


def calculate_maintenance_priority(**args):
    c = Costs(**args)
    ratios = [
        c.failure_probability,
        (c.asset_criticality - 1) / 4,
        min(c.downtime_hours / RULE["hours_cap"], 1),
        min(c.repair_cost / RULE["cost_cap"], 1),
    ]
    parts = {
        key: 100 * RULE["weights"][key] * value
        for key, value in zip(Costs.model_fields, ratios)
    }
    score = math.fsum(parts.values())
    return {
        "score": score,
        "level": "P1" if score >= RULE["P1"] else "P2" if score >= RULE["P2"] else "P3",
        "contributions": parts,
    }


def mock_predict(d):
    power = d.rotational_speed_rpm * d.torque_nm * math.pi / 30
    twf = d.tool_wear_min >= 210
    flags = [
        d.process_temperature_k - d.air_temperature_k < 8.6
        and d.rotational_speed_rpm < 1380,
        power < 3500 or power > 9000,
        d.tool_wear_min * d.torque_nm > {"L": 11000, "M": 12000, "H": 13000}[d.type],
    ]
    factors = ["温差", "功率", "磨损扭矩乘积"]
    all_factors = ["刀具磨损", *factors]
    all_flags = [twf, *flags]

    def risk(flag, names):
        return {
            "probability": 0.84 if flag else 0.06,
            "alert": flag,
            "risk_level": "high" if flag else "low",
            "top_factors": names,
        }

    active = [f for f, b in zip(all_factors, all_flags) if b]
    return {
        "model_version": "mock-v1",
        "overall": risk(any(all_flags) or d.torque_nm >= 70, active[:3] or ["扭矩"]),
        "modes": [
            dict(code=k, **risk(b, [f])) for k, b, f in zip(CODES, flags, factors)
        ],
        "disabled_modes": ["TWF"],
    }


def tokens(s):
    out = re.findall(r"[a-z0-9]+", s.lower())
    for word in re.findall("[一-鿿]+", s):
        out.extend(word[i : i + 2] for i in range(len(word) - 1))
    return out


class Tools:
    def __init__(self, live=False, use_v4=False):
        self.live = live
        self.use_v4 = use_v4
        self.model = import_module("src.model.bridge") if live or use_v4 else None
        self.ranges = (
            self.model.RANGES
            if self.model
            else dict(
                zip(
                    list(Device.model_fields)[1:],
                    [
                        (295.3, 304.5),
                        (305.7, 313.8),
                        (1168, 2886),
                        (3.8, 76.6),
                        (0, 253),
                    ],
                )
            )
        )
        if set(self.ranges) != set(Device.model_fields) - {"type"}:
            raise ValueError("模型范围字段不完整")
        path = ROOT / (
            "knowledge_base/cards.json"
            if (live or use_v4)
            else "fixtures/cards.json"
        )
        self.cards = [Card(**c) for c in json.loads(path.read_text("utf8"))]
        self.docs = [
            tokens(c.mode + " " + c.title + " " + c.excerpt) for c in self.cards
        ]
        self.index = BM25Okapi(self.docs) if self.docs else None
        self.retriever = None
        if use_v4 or (live and (ROOT / "knowledge_base/cards").is_dir()):
            from src.knowledge_base.retriever import MaintenanceRetriever

            self.retriever = MaintenanceRetriever(ROOT / "knowledge_base")
        self.registry = {
            PRED: (Device, self.predict_maintenance_risk),
            SEARCH: (Query, self.search_maintenance_sop),
            SCORE: (Costs, calculate_maintenance_priority),
        }

    def predict_maintenance_risk(self, **args):
        d = Device(**args)
        raw = self.model.predict(d.model_dump()) if self.model else mock_predict(d)
        p = Prediction.model_validate(raw)
        if self.model and p.model_version.lower().startswith("mock"):
            raise ValueError("模拟模型")
        return dict(
            **p.model_dump(),
            predicted_modes=[m.code for m in p.modes if m.alert],
            unpredictable_modes=["RNF"],
            top_factors=p.overall.top_factors,
        )

    @staticmethod
    def _chunk_to_card(chunk):
        allowed = {"TWF", "HDF", "PWF", "OSF", "GENERAL"}
        modes = chunk.get("modes") or ["GENERAL"]
        mode = next((item for item in modes if item in allowed), "GENERAL")
        return {
            "id": chunk["chunk_id"],
            "title": f"{chunk['title']}｜{chunk['section']}",
            "mode": mode,
            "excerpt": chunk["snippet"],
            "source": chunk["source"],
            "scope": chunk["scope"],
        }

    def search_maintenance_sop(self, **args):
        q = Query(**args)
        if self.retriever is not None:
            text = " ".join([q.query, *q.modes, *q.top_factors])
            if q.modes:
                found = self.retriever.search_by_modes(
                    text,
                    q.modes,
                    top_k_per_mode=2 if not q.top_factors else 1,
                    top_general=0,
                )
            else:
                found = self.retriever.search(text, modes=["GENERAL"], top_k=2)
            return [self._chunk_to_card(chunk) for chunk in found["results"]]
        terms = tokens(" ".join([q.query, *q.modes, *q.top_factors]))
        if not self.index:
            return []
        scores = self.index.get_scores(terms)
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        groups = q.modes or ["GENERAL"]
        matches = []
        for mode in dict.fromkeys(groups):
            for index in order:
                card = self.cards[index]
                if card.mode != mode:
                    continue
                if q.modes or set(terms).intersection(self.docs[index]):
                    matches.append(card.model_dump())
                    break
        return matches
