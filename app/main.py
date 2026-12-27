import os
import uuid

import streamlit as st

from src.agent.graph import CHECK_FOLLOW_UP, EXPLAIN_FOLLOW_UP, Agent, report
from src.agent.samples import samples
from src.agent.tools import LABELS, NAMES, PRED, SCORE, SEARCH

st.set_page_config(
    page_title="AI4I · 设备维护",
    layout="wide",
    page_icon=":material/precision_manufacturing:",
)
live = os.getenv("AI4I_MODE", "v4")
if live not in ("mock", "v4", "live"):
    st.error("AI4I_MODE 仅支持 mock、v4 或 live")
    st.stop()


if live == "live":
    if not os.getenv("DEEPSEEK_API_KEY"):
        st.error("请先配置 DEEPSEEK_API_KEY。")
        st.stop()


@st.cache_resource
def get_agent(mode):
    return Agent(live=mode == "live", use_v4=mode == "v4")


try:
    with st.spinner("正在加载维护工具和模型…"):
        agent = get_agent(live)
except (ImportError, OSError, ValueError, AttributeError, RuntimeError):
    st.error("初始化失败，请检查模型桥接模块、范围元数据与排查卡文件。")
    st.stop()

state = st.session_state
if "session" not in state:
    state.session = uuid.uuid4().hex
names = {PRED: "风险预测", SEARCH: "排查卡检索", SCORE: "优先级计算"}
with st.sidebar:
    st.subheader("AI4I  /  维护工作台")
    st.caption(
        "模拟预测 · 示例知识库 · 离线规划"
        if live == "mock"
        else "随机森林 v4 · C 知识库 · 离线规划"
        if live == "v4"
        else "随机森林 v4 · C 知识库 · DeepSeek"
    )
    if st.button("新建会话", icon=":material/add:", use_container_width=True):
        state.clear()
        st.rerun()
    source = st.radio(
        "输入来源", ["设备表单", "CSV 样本", "仅自然语言"], horizontal=True
    )
    fields = {}
    if source != "仅自然语言":
        if source == "CSV 样本":
            uid = st.number_input("样本 UDI", 1, 10000, 1)
            fields.update(samples()[uid])
            st.caption("ai4i2020.csv · 仅载入六项输入")
            for k, v in fields.items():
                st.write(f"{LABELS[k]}　{v}")
        else:
            fields["type"] = st.selectbox("产品类型", ["M", "L", "H"])
            for k, v in zip(list(LABELS)[1:6], [298.9, 309.0, 1300, 65.0, 220]):
                fields[k] = st.number_input(LABELS[k], value=v)
        st.divider()
        for k, v in zip(list(LABELS)[7:], [5, 4.0, 12000.0]):
            fields[k] = st.number_input(LABELS[k], value=v)
    st.caption("会话 " + state.session[:8])

st.title("设备风险分析")
if live == "v4":
    st.info(
        "已接入 A 的 v4 模型与 C 的 36 段维护知识库。TWF 模型未部署，RNF 不预测；"
        "当前由本地规则规划，配置 DEEPSEEK_API_KEY 并将 AI4I_MODE 设为 live 可启用 DeepSeek。"
    )
if live == "mock":
    st.info("模拟模式 · 概率和排查卡仅用于开发验证。CSV 样本取自 AI4I 2020。")
question = st.text_area(
    "分析需求",
    value="综合分析故障风险、检查建议和维修优先级。" if fields else "",
    key="question" + source,
    placeholder="输入完整数据，或追问「那应该检查什么？」",
    height=85,
)
if fields:
    st.caption("设备和费用参数以左侧为准。可切换到「仅自然语言」输入自己的追问。")
elif not state.get("has_prediction"):
    st.caption("要追问上次结果，请先在本会话完成一次设备分析。")
run = st.button("运行分析", type="primary", icon=":material/play_arrow:")
follow = state.get("has_prediction", False) and st.button(
    "追问上次结果：先检查什么？", icon=":material/forum:"
)
explain = state.get("has_prediction", False) and st.button("查看判断依据")
last = state.get("last")
confirm = False
if last and last["error"] == "CONFIRM_RANGE" and not (run or follow or explain):
    st.warning(last["answer"])
    st.json(last["pending"]["intent"]["fields"])
    confirm = st.button("确认以上数据并继续")
if run or confirm or follow or explain:
    label = (
        "正在整理上次判断依据…" if explain
        else "正在检索上次预测对应的排查卡…" if follow
        else "正在执行计划…"
    )
    with st.spinner(label):
        request = (
            EXPLAIN_FOLLOW_UP if explain else CHECK_FOLLOW_UP if follow
            else "确认上次数据" if confirm else question
        )
        state.last = agent.ask(
            request,
            state.session,
            {} if explain or follow or confirm else fields,
            confirmed=confirm,
        )
        if PRED in state.last["results"]:
            state.has_prediction = True
    st.rerun()

if not last:
    st.subheader("可尝试的问题")
    st.write("仅预测设备风险　 /　 检索 PWF 和 OSF 检查步骤　 /　 综合分析")
    st.caption(
        "在「仅自然语言」下可单独计算，例如「故障概率 60%，重要度 5，停机 4 小时，维修费用 12000 元，计算优先级」。"
    )
    st.stop()

st.caption(
    "上次请求 · " + last["text"] + "　 |　 " + str(last["events"][-1]["ms"]) + " ms"
)
if last["error"] and last["error"] != "CONFIRM_RANGE":
    hints = {
        "LLM_UNAVAILABLE": "DeepSeek 暂时未响应。可在当前页面重试，继续使用本会话的预测结果。",
        "INVALID_JSON": "DeepSeek 返回格式异常，请在当前页面重试。",
        "UNVERIFIED_ANSWER": "DeepSeek 的答复未通过证据校验。下方可查看已完成的工具结果。",
    }
    st.error(hints.get(last["error"], last["answer"]))
results = last["results"]
p = results.get(PRED)
if last["outside"]:
    st.warning("超出参考范围 · 低置信度")
if p:
    cols = st.columns(3)
    cols[0].metric("总体故障概率", f"{p['overall']['probability']:.2%}")
    cols[1].metric("预警模式", " / ".join(p["predicted_modes"]) or "无")
    score = results.get(SCORE)
    cols[2].metric(
        "维护优先级", f"{score['level']} · {score['score']:.2f}" if score else "—"
    )
    st.caption(
        "模型 " + p["model_version"] + "　·　TWF 未部署　·　RNF 随机故障无法可靠预测"
    )
    if p["overall"].get("threshold") is not None:
        st.caption(
            f"总体预警阈值 {p['overall']['threshold']:.2%} · "
            + ("已预警" if p["overall"]["alert"] else "未预警")
        )
    for m in p["modes"]:
        left, mid, right = st.columns([2, 5, 2])
        left.write(m["code"] + "　" + NAMES[m["code"]])
        if m.get("threshold") is not None:
            left.caption(
                f"阈值 {m['threshold']:.2%}"
                + (" · 低置信度" if m["confidence"] == "low" else "")
            )
        mid.progress(m["probability"])
        right.write(f"{m['probability']:.2%}　" + ("预警" if m["alert"] else "未预警"))
answer, trace, logs = st.tabs(["分析结果", "执行计划与耗时", "脱敏日志"])
with answer:
    if not last["error"]:
        st.text(last["answer"])
    elif any(e["tool"] == "answer" for e in last["events"]) and results:
        st.caption("已完成的工具结果")
        st.text("\n\n".join(report(results, last["outside"], []).values()))
    if SCORE in results:
        with st.expander("优先级分值构成"):
            for k, v in results[SCORE]["contributions"].items():
                st.write(f"{LABELS[k]}　+{v:.2f}")
with trace:
    for n, step in enumerate(last["steps"], 1):
        name = step["tool"]
        event = next((x for x in last["events"] if x["tool"] == name), None)
        status = (
            (event["error_code"] or "完成") + f" · {event['ms']} ms"
            if event
            else "未执行"
        )
        with st.expander(f"{n}　{names[name]}　{status}"):
            st.json(step)
            if event:
                st.json(event)
    if not last["steps"]:
        st.caption("本次未生成可执行步骤。")
with logs:
    for event in last["events"]:
        with st.expander(f"{event['tool']}　{event['ms']} ms"):
            st.json(event)
