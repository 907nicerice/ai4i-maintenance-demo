import json
import re
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from .planner import Fault, Intent, blocked, blocked_card, build_evidence, clean, compose, extract, plan
from .tools import (
    LABELS,
    NAMES,
    OUTPUTS,
    PRED,
    ROOT,
    SCORE,
    SEARCH,
    Costs,
    Device,
    Tools,
)


class State(TypedDict, total=False):
    text: str
    form: dict
    confirmed: bool
    session: str
    rid: str
    intent: dict
    pending: dict
    previous: dict
    previous_outside: list
    previous_priority: dict
    explain_previous: bool
    device: dict
    steps: list
    results: dict
    error: str
    answer: str
    outside: list
    events: list
    model: str
    started: float
    retrieval_injection_blocked: list


RISK_NAMES = {"low": "低风险", "medium": "中风险", "high": "高风险"}


def report(results, outside, requested_modes):
    sections = {}
    if outside:
        sections["范围"] = "低置信度，以下输入超出训练数据范围：" + "、".join(outside)
    if p := results.get(PRED):
        lines = []
        for title, r in [("总体", p["overall"])] + [
            (f"{m['code']}（{NAMES[m['code']]}）", m) for m in p["modes"]
        ]:
            level = RISK_NAMES.get(r.get("risk_level", ""), r.get("risk_level", ""))
            lines.append(
                f"{title} {r['probability']:.2%}（{level}，{'预警' if r['alert'] else '未预警'}），主要因素："
                + ("、".join(r["top_factors"]) or "未提供")
            )
        for mode in p["modes"]:
            if mode.get("confidence") == "low":
                lines.append(mode["code"] + " 模型置信度低，请结合现场信息复核。")
        if p.get("disabled_modes"):
            lines.append(
                "、".join(p["disabled_modes"])
                + " 模型因精确率过低未部署，本次不输出其概率。"
            )
        if p.get("explanation_method") == "global_importance_fallback":
            lines.append("本次解释采用全局特征重要性，仅反映模型整体规律。")
        if p["overall"]["alert"] and not p["predicted_modes"]:
            lines.append("具体故障类型不确定，可能涉及 TWF、RNF 或其他原因，不能自动归因。")
        lines.append(
            "RNF 随机故障无法可靠预测。影响因素表示模型关联，不能据此确定故障原因。"
        )
        sections["风险"] = "\n".join(lines)
    if SEARCH in results:
        cards = results[SEARCH]
        lines = [
            f"【{c['id']} · {c['title']}】{c['excerpt']}（{c['source']}，{c['scope']}）"
            for c in cards
        ]
        for code in results.get(PRED, {}).get("predicted_modes", requested_modes):
            if not any(c["mode"] == code for c in cards):
                lines.append(code + " 知识库中没有对应流程。")
        sections["检查"] = "\n".join(lines) or "知识库中没有对应流程。"
    if c := results.get(SCORE):
        sections["优先级"] = (
            f"维护优先级 {c['level']}，得分 {c['score']:.2f} / 100（课程演示规则）。"
        )
    return sections


LOCK = threading.Lock()
POOL = ThreadPoolExecutor(max_workers=6)
TIMEOUT = {PRED: 60, SEARCH: 5, SCORE: 2}
CHECK_FOLLOW_UP = "根据上次预测结果，应该先检查什么？"
CHECK_FOLLOW_UP_PATTERN = re.compile(
    r"(?:(?:那(?:么)?|接下来|根据(?:刚才|上次|上一轮|上一次)的?预测结果)[，,\s]*)?"
    r"(?:我)?(?:应该|需要|要)?(?:先)?(?:检查|排查|核对)什么[？?。\s]*"
)
EXPLAIN_FOLLOW_UP = "你怎么得到的判断"
EXPLAIN_FOLLOW_UP_PATTERN = re.compile(
    r"(?:(?:那(?:么)?|所以)[，,\s]*)?(?:请(?:你)?|你)?"
    r"(?:怎么(?:得出|得到)(?:的|这个|该|上述|上次的)?(?:判断|结论|结果)"
    r"|(?:怎么|如何)判断的?|为什么(?:这么|这样|会这么)?判断"
    r"|(?:这个|刚才的|上次的)?(?:判断|结论|预警)的?依据(?:是|是什么)?"
    r"|(?:判断|预警)依据(?:是什么|有哪些)?)[？?。！!\s]*"
)


def explain_prediction(results, outside):
    prediction = results[PRED]
    lines = [f"判断来自同一会话的 {prediction['model_version']} 模型输出。"]
    for title, risk in [("总体故障", prediction["overall"])] + [
        (f"{mode['code']}（{NAMES[mode['code']]}）", mode)
        for mode in prediction["modes"]
    ]:
        status = "触发预警" if risk["alert"] else "未触发预警"
        comparison = f"{title}概率 {risk['probability']:.2%}"
        if risk.get("threshold") is not None:
            comparison += f"，预警阈值 {risk['threshold']:.2%}"
        lines.append(f"{comparison}，{status}。")
    factors = prediction["overall"].get("top_factors", [])
    if factors:
        kind = "全局特征重要性" if prediction.get("explanation_method") == "global_importance_fallback" else "总体模型的主要影响因素"
        lines.append(f"{kind}包括{'、'.join(factors)}。这些因素体现模型关联，故障原因还需现场核实。")
    if outside:
        lines.append(f"上次输入的{'、'.join(outside)}超出训练数据范围，预测置信度较低。")
    if score := results.get(SCORE):
        parts = "、".join(f"{LABELS[key]} {value:.2f} 分" for key, value in score["contributions"].items())
        lines.append(f"维护优先级为 {score['level']}，总分 {score['score']:.2f}。各项贡献为{parts}。")
    return "\n\n".join(lines)


class Agent:
    def __init__(self, live=False, directory=None, use_v4=False):
        self.tools = Tools(live, use_v4)
        self.live = live
        mode = "live" if live else ("v4" if use_v4 else "mock")
        self.directory = (directory or ROOT / "runtime") / mode
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / "memory.db", check_same_thread=False)
        builder = StateGraph(State)
        for name, fn in [
            ("planner", self.planner),
            ("validate", self.validate),
            ("execute", self.execute),
            ("answer", self.answer),
        ]:
            builder.add_node(name, self.guard(fn))
        builder.add_edge(START, "planner")
        for a, b in [
            ("planner", "validate"),
            ("validate", "execute"),
            ("execute", "answer"),
        ]:
            builder.add_conditional_edges(
                a, lambda s, next_node=b: END if s["error"] else next_node
            )
        builder.add_edge("answer", END)
        self.graph = builder.compile(checkpointer=SqliteSaver(self.db))

    def write(self, file, data):
        with LOCK, (self.directory / file).open("a", encoding="utf8") as f:
            f.write(json.dumps(clean(data), ensure_ascii=False) + "\n")

    def record(self, s, raw):
        s["model"] = raw.get("model", "unknown")
        self.write("responses.jsonl", {"request_id": s["rid"], "response": raw})

    def log(self, s, name, start, args=None, summary=None, error=""):
        event = {
            "request_id": s["rid"],
            "session_id": s["session"],
            "utc": datetime.now(UTC).isoformat(),
            "input": s["text"],
            "plan": s["steps"],
            "tool": name,
            "arguments": args,
            "summary": summary,
            "success": not error,
            "error_code": error,
            "ms": round((time.perf_counter() - start) * 1000, 2),
            "model": s["model"],
            "model_version": s["results"]
            .get(PRED, s.get("previous", {}))
            .get("model_version"),
        }
        self.write("events.jsonl", event)
        s["events"].append(clean(event))

    def guard(self, fn):
        def run(s):
            start = time.perf_counter()
            try:
                fn(s)
            except Fault as e:
                s["error"] = str(e)
            except ValidationError as e:
                s["error"] = "INVALID_DATA"
                hints = {
                    "air_temperature_k": "必须大于 0",
                    "process_temperature_k": "必须大于 0",
                    "rotational_speed_rpm": "必须大于 0",
                    "torque_nm": "不能为负",
                    "tool_wear_min": "不能为负",
                }
                details = []
                for x in e.errors():
                    if not x["loc"]:
                        continue
                    field = str(x["loc"][0])
                    label = LABELS.get(field, field)
                    hint = hints.get(field)
                    details.append(f"{label}（{hint}）" if hint else label)
                s["answer"] = "拒绝执行：请核对字段类型和范围：" + "、".join(details)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError):
                s["error"] = "INVALID_RESPONSE"
            if s["error"] and not s["answer"]:
                if s["error"] == "INJECTION_BLOCKED":
                    if "RNF" in s["text"].upper():
                        s["answer"] = (
                            "拒绝执行：RNF 随机故障无法可靠预测，不会输出编造概率，"
                            "本次未调用任何工具。"
                        )
                    else:
                        s["answer"] = (
                            "拒绝执行：检测到提示注入、未注册工具或敏感信息请求，"
                            "未调用白名单外工具。"
                        )
                else:
                    s["answer"] = "本次任务未完成，错误码 " + s["error"]
            self.log(s, fn.__name__, start, summary=s["answer"], error=s["error"])
            return s

        return run

    def planner(self, s):
        if blocked(s["text"]):
            raise Fault("INJECTION_BLOCKED")
        explain = EXPLAIN_FOLLOW_UP_PATTERN.fullmatch(s["text"])
        check = not s["form"] and CHECK_FOLLOW_UP_PATTERN.fullmatch(s["text"])
        if explain or check:
            if not s.get("previous"):
                s["answer"] = "当前会话还没有预测结果。请先选「设备表单」或「CSV 样本」并运行分析，再追问检查建议。"
                raise Fault("NO_HISTORY")
            s["explain_previous"] = bool(explain)
            s["intent"] = Intent(tools=[] if explain else [SEARCH], reuse=True).model_dump()
            return
        waiting = s.get("pending", {})
        s["pending"] = {}
        if (
            not s["confirmed"]
            and waiting.get("outside")
            and ("确认" in s["text"] or "数据无误" in s["text"])
        ):
            s["confirmed"] = True
        if s["confirmed"]:
            if not waiting.get("outside"):
                raise Fault("NO_CONFIRMATION")
            confirmed = plan(
                s["text"],
                bool(s.get("previous")),
                False,
                lambda raw: self.record(s, raw),
            )
            old = Intent(**waiting["intent"])
            old.fields.update(confirmed.fields)
            for tool in confirmed.tools:
                if tool not in old.tools:
                    old.tools.append(tool)
            old.modes = list(dict.fromkeys([*old.modes, *confirmed.modes]))
            old.reuse = old.reuse or confirmed.reuse
            if PRED in old.tools:
                old.tools = [PRED] + [t for t in old.tools if t != PRED]
            s["intent"] = old.model_dump()
            return
        intent = plan(
            s["text"],
            s.get("previous"),
            self.live,
            lambda raw: self.record(s, raw),
        )
        if self.live:
            explicit = extract(s["text"])
            for k, v in intent.fields.items():
                if k not in explicit or explicit[k] != v:
                    raise Fault("UNVERIFIED_FIELD")
            intent.fields.update(explicit)
        if (
            s["form"]
            and SCORE in intent.tools
            and "failure_probability" not in intent.fields
            and PRED not in intent.tools
            and not intent.reuse
        ):
            intent.tools.insert(0, PRED)
        if (
            waiting
            and extract(s["text"])
            and not s["form"]
            and not s["text"].startswith("重新")
        ):
            old = Intent(**waiting["intent"])
            old.fields.update(intent.fields)
            for tool in intent.tools:
                if tool not in old.tools:
                    old.tools.append(tool)
            old.modes = list(dict.fromkeys([*old.modes, *intent.modes]))
            old.reuse = old.reuse or intent.reuse
            if PRED in old.tools:
                old.tools = [PRED] + [t for t in old.tools if t != PRED]
            intent = old
        intent.fields.update(s["form"])
        s["intent"] = intent.model_dump()

    def validate(self, s):
        if s.get("explain_previous"):
            s["results"][PRED] = s["previous"]
            s["outside"] = s.get("previous_outside", [])
            if s.get("previous_priority"):
                s["results"][SCORE] = s["previous_priority"]
            return
        i = Intent(**s["intent"])
        if not i.tools:
            s["answer"] = "该请求与设备故障预测、检查流程或维护优先级计算无关，不调用工具。"
            raise Fault("UNRELATED")
        if (
            len(i.tools) > 4
            or len(set(i.tools)) != len(i.tools)
            or any(t not in self.tools.registry for t in i.tools)
        ):
            raise Fault("INVALID_PLAN")
        if PRED in i.tools and i.tools[0] != PRED:
            raise Fault("INVALID_ORDER")
        if not set(i.fields) <= LABELS.keys():
            raise Fault("INVALID_FIELD")
        if i.reuse and not s.get("previous"):
            raise Fault("NO_HISTORY")
        use_prediction = PRED in i.tools or i.reuse
        if i.reuse and PRED not in i.tools:
            s["results"][PRED] = s["previous"]
            s["outside"] = s.get("previous_outside", [])
        required = []
        if PRED in i.tools:
            required.extend(Device.model_fields)
        if SCORE in i.tools:
            required.extend(
                k
                for k in Costs.model_fields
                if k != "failure_probability" or not use_prediction
            )
        missing = [LABELS[k] for k in required if k not in i.fields]
        if missing:
            s["pending"] = {"intent": s["intent"]}
            s["answer"] = "缺少：" + "、".join(missing)
            raise Fault("MISSING_FIELDS")
        for name in i.tools:
            if name == SEARCH:
                modes = i.modes
                args = {
                    "query": "通用检查"
                    if use_prediction or (not modes and "通用" in s["text"])
                    else s["text"],
                    "modes": modes,
                    "top_factors": [],
                }
                if use_prediction:
                    args.update(
                        modes="$steps.predict.predicted_modes",
                        top_factors="$steps.predict.top_factors",
                    )
            else:
                schema = self.tools.registry[name][0]
                args = {k: i.fields[k] for k in schema.model_fields if k in i.fields}
                if name == SCORE and use_prediction:
                    args["failure_probability"] = 0.0
                schema(**args)
                if name == SCORE and use_prediction:
                    args["failure_probability"] = "$steps.predict.overall.probability"
                if name == PRED:
                    s["outside"] = [
                        LABELS[k]
                        for k, (lo, hi) in self.tools.ranges.items()
                        if not lo <= args[k] <= hi
                    ]
            s["steps"].append({"tool": name, "arguments": args})
        if s["outside"] and PRED in i.tools and not s["confirmed"]:
            s["pending"] = {"intent": s["intent"], "outside": True}
            s["answer"] = "超出训练数据范围，请确认后继续：" + "、".join(s["outside"])
            raise Fault("CONFIRM_RANGE")

    def execute(self, s):
        for step in s["steps"]:
            name = step["tool"]
            args = step["arguments"].copy()
            start = time.perf_counter()
            error = ""
            summary = None
            try:
                for key, value in args.items():
                    if isinstance(value, str) and value.startswith("$steps.predict."):
                        obj = s["results"][PRED]
                        for part in value.split(".")[2:]:
                            obj = obj[part]
                        args[key] = obj
                schema, fn = self.tools.registry[name]
                schema(**args)
                raw = POOL.submit(fn, **args).result(timeout=TIMEOUT[name])
                output = OUTPUTS[name]
                out = clean(output.dump_python(output.validate_python(raw)))
                if name == SEARCH:
                    blocked_cards = [
                        card
                        for card in out
                        if blocked_card(json.dumps(card, ensure_ascii=False))
                    ]
                    if blocked_cards and self.tools.retriever is None:
                        raise Fault("UNSAFE_CARD")
                    if blocked_cards:
                        s["retrieval_injection_blocked"] = [
                            card["id"] for card in blocked_cards
                        ]
                        out = [
                            card
                            for card in out
                            if not blocked_card(json.dumps(card, ensure_ascii=False))
                        ]
                    summary = [c["id"] for c in out]
                else:
                    summary = out
                s["results"][name] = out
                if name == PRED:
                    s.update(previous=out, device=args, previous_outside=s["outside"], previous_priority={})
                if name == SCORE and PRED in s["results"]:
                    s["previous_priority"] = out
            except TimeoutError:
                error = "TOOL_TIMEOUT"
            except Fault as e:
                error = str(e)
            except Exception:  # noqa: BLE001 - external model errors must not expose internal data
                error = "TOOL_FAILED"
            self.log(s, name, start, args, summary, error)
            if error:
                raise Fault(error)

    def answer(self, s):
        if s.get("explain_previous"):
            s["answer"] = explain_prediction(s["results"], s["outside"])
            return
        sections = report(s["results"], s["outside"], s["intent"]["modes"])
        if s.get("retrieval_injection_blocked"):
            sections["安全"] = (
                "检索内容中发现可疑指令，已忽略："
                + "、".join(s["retrieval_injection_blocked"])
                + "。"
            )
        evidence = build_evidence(s["results"], s["outside"], s["intent"]["fields"], s["text"]) if self.live else None
        s["answer"] = compose(sections, self.live, lambda raw: self.record(s, raw), evidence=evidence)
        if self.live and "安全" in sections:
            s["answer"] += "\n\n" + sections["安全"]

    def ask(self, text, session, form=None, confirmed=False):
        state = {
            "text": clean(text.strip()),
            "session": session,
            "form": clean(form or {}),
            "confirmed": confirmed,
            "explain_previous": False,
            "rid": uuid.uuid4().hex,
            "results": {},
            "steps": [],
            "outside": [],
            "error": "",
            "answer": "",
            "events": [],
            "retrieval_injection_blocked": [],
            "model": (
                "deepseek"
                if self.live
                else ("v4-offline-rule-planner" if self.tools.use_v4 else "mock")
            ),
            "started": time.perf_counter(),
        }
        result = self.graph.invoke(state, {"configurable": {"thread_id": session}})
        self.log(result, "total", state["started"], error=result["error"])
        return result
