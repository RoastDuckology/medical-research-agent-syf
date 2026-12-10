"""Interactive research workbench: execute, inspect, replay and export runs."""
import json
import importlib.util
import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.presentation import demo_run, flow_dot, public_state
from config.settings import get_settings

st.set_page_config(page_title="Agent 实验台", page_icon=":material/science:", layout="wide")
for key, default in {"runs": {}, "selected_run": None, "question": "", "active_run_id": ""}.items():
    st.session_state.setdefault(key, default)


def remember(run):
    st.session_state.runs[run["id"]] = run
    while len(st.session_state.runs) > 10:
        del st.session_state.runs[next(iter(st.session_state.runs))]
    st.session_state.selected_run = run["id"]


def render_overview(state):
    runtime = state.get("runtime", {})
    metrics = state.get("run_metrics", {})
    limits = runtime.get("limits", {})
    with st.container(horizontal=True):
        st.metric("模型请求", metrics.get("llm_calls", runtime.get("llm_calls", "—")), border=True)
        st.metric("工具动作", metrics.get("tool_calls", runtime.get("tool_calls", "—")), border=True)
        st.metric("证据数量", len(state.get("retrieved_documents", [])) + len(state.get("research_results", [])), border=True)
        seconds = metrics.get("latency_seconds")
        st.metric("总耗时", f"{seconds:.1f} s" if seconds is not None else "—", border=True)
    for key, label in (("llm_calls", "模型请求预算"), ("tool_calls", "工具动作预算")):
        if key in limits:
            count, maximum = runtime.get(key, 0), limits[key]
            st.progress(min(1.0, count / max(1, maximum)), text=f"{label} · {count} / {maximum}")
    st.graphviz_chart(flow_dot(state), width="stretch")
    st.caption("蓝色表示下一执行位置；结束时标记结束节点。进度在节点完成后更新。")


def render_details(state, key):
    answer_tab, plan_tab, tools_tab, evidence_tab, review_tab = st.tabs(["回答", "研究计划", "工具轨迹", "证据浏览", "审核结果"])
    with answer_tab:
        st.markdown(state.get("report") or "尚未生成回答。")
        if state.get("report_error"):
            st.warning(state["report_error"])
        reason = state.get("run_metrics", {}).get("stop_reason")
        if reason:
            st.caption(f"停止原因：{reason}")
    with plan_tab:
        plan = state.get("plan", [])
        if not plan:
            st.caption("此阶段没有研究计划；ReAct 模式无需显式计划。")
        for index, task in enumerate(plan, 1):
            with st.container(border=True):
                if isinstance(task, dict):
                    st.markdown(f"**{task.get('id', index)} · {task.get('question', '')}**")
                    st.caption("依赖：" + (", ".join(task.get("depends_on", [])) or "无") + "　信息源：" + ", ".join(task.get("sources", [])))
                    st.write("完成条件：" + task.get("completion_condition", ""))
                else:
                    st.write(f"{index}. {task}")
    with tools_tab:
        trace = state.get("reasoning_trace", [])
        if not trace:
            st.caption("尚无工具调用。")
        for index, item in enumerate(trace, 1):
            with st.expander(f"{index:02d} · {item.get('action', '工具')} · {item.get('status', '已记录')}", expanded=index == len(trace)):
                st.write(item.get("observation", ""))
                st.json(item.get("arguments", {}))
                st.caption(f"尝试次数：{item.get('attempts', '—')}　耗时：{item.get('latency_seconds', '—')} s")
    with evidence_tab:
        documents = [*state.get("retrieved_documents", []), *state.get("research_results", [])]
        if not documents:
            st.caption("尚未获取证据。")
        else:
            term = st.text_input("筛选证据", placeholder="输入文件名、标题或内容关键词", key=f"filter-{key}")
            matches = [doc for doc in documents if term.casefold() in json.dumps(doc, ensure_ascii=False).casefold()]
            for index, doc in enumerate(matches, 1):
                title = doc.get("filename") or doc.get("title") or doc.get("name") or doc.get("source") or "资料"
                with st.expander(f"{index}. {title}", expanded=len(matches) == 1):
                    st.caption(f"来源 ID：{doc.get('source_id', '—')}　页码：{doc.get('page_start', '—')}")
                    st.write(doc.get("content") or doc.get("summary") or doc.get("description") or doc.get("abstract") or "无文本摘要")
                    url = doc.get("url") or doc.get("html_url")
                    if isinstance(url, str) and url.startswith(("https://", "http://")):
                        st.link_button("查看原始来源", url)
                    st.json({k: doc[k] for k in ("memory_score", "fusion_score", "rerank_score") if k in doc})
            if not matches:
                st.caption("没有匹配的证据。")
    with review_tab:
        review, reflection = state.get("review", {}), state.get("reflection", {})
        if not review and not reflection:
            st.caption("尚未执行审核。")
        else:
            if reflection.get("passed"):
                st.success("当前审核通过")
            else:
                st.warning("当前回答需要核查")
            st.caption("自主模式使用模型审核；固定模式使用规则检查，均不等同于人工事实核验。")
            st.json(review or reflection)


st.title("Agent 实验台")
st.caption("提出问题 → 观察执行 → 检查证据 → 回放决策")
settings = get_settings()
with st.sidebar:
    st.subheader("实验设置")
    mode = st.selectbox("执行模式", ["planned", "react", "fixed"], format_func=lambda x: {"planned": "规划式 ReAct", "react": "ReAct", "fixed": "固定工作流"}[x])
    st.caption({"planned": "先拆解任务，再自主检索；证据不足时可重规划。", "react": "逐步选择工具，根据观察继续行动。", "fixed": "按预设工作流执行，用于基线对照。"}[mode])
    st.caption(f"模型：{settings.llm_model}")
    st.caption("API 凭据已配置" if settings.deepseek_api_key else "未配置 API：可先查看演示记录")
    if settings.embedding_model != "hash" and importlib.util.find_spec("langchain_huggingface") is None:
        st.warning("当前 Python 环境缺少语义检索依赖。演示可用；真实本地检索需要安装完整 requirements.txt。")
    if st.button("体验演示记录", icon=":material/play_circle:", width="stretch"):
        remember(demo_run())
        st.rerun()
    if st.button("清空会话记录", icon=":material/clear_all:", disabled=not st.session_state.runs):
        st.session_state.runs = {}
        st.session_state.selected_run = None
        st.rerun()
    st.caption("清空只移除界面记录，保留磁盘上的自主检查点。")
    with st.expander("知识库与恢复"):
        st.caption("使用项目现有知识库；构建操作只在点击后执行。")
        if st.button("检查或构建知识库", icon=":material/database:"):
            try:
                from agent.chat_service import ensure_knowledge_base
                with st.spinner("检查知识库…"):
                    stats = ensure_knowledge_base()
                st.success("知识库已就绪。" if not stats else f"索引已更新，新增 {stats.get('added', 0)} 条。")
            except Exception as exc:
                st.error(f"知识库检查失败：{type(exc).__name__}。请检查运行环境与向量库配置。")
        with st.form("resume"):
            resume_id = st.text_input("运行 ID", value=st.session_state.active_run_id)
            resume = st.form_submit_button("恢复运行")
        st.caption("恢复自主模式检查点，沿用原预算和截止时间。已完成运行只读取结果。")
    st.caption("日报请求始终采用固定工作流。")

with st.container(border=True):
    st.subheader("开始一次研究", anchor=False)
    examples = {"实验进度": "总结本地实验进度记录中 StereoVLA 和 LeWM 的主要结论与待验证问题", "论文问答": "In the LeWorldModel paper, how is CEM used for planning?", "论文与代码": "查找 StereoVLA 相关论文和开源代码", "生成日报": "generate daily brief"}
    with st.container(horizontal=True):
        for label, question in examples.items():
            if st.button(label):
                st.session_state.question = question
    with st.form("research"):
        query = st.text_area("研究问题", key="question", height=100, placeholder="输入问题，或点击上方示例填入…")
        submitted = st.form_submit_button("开始研究", type="primary", icon=":material/arrow_forward:")
    st.caption("真实运行会调用配置的模型和工具；点击示例只填入问题。")

output = st.empty()
if submitted or resume:
    if (not resume and not query.strip()) or (resume and not resume_id.strip()):
        st.warning("请先填写问题或要恢复的运行 ID。")
    elif not resume and mode != "fixed" and not settings.deepseek_api_key:
        st.warning("自主模式需要 API 凭据；配置项目 .env 后重试，或先体验演示记录。")
    else:
        identity = resume_id.strip() if resume else uuid4().hex
        st.session_state.active_run_id = identity
        run = {"id": identity, "label": f"{mode} · {(query if not resume else identity)[:45]}", "demo": False, "steps": [], "state": {}, "error": ""}
        try:
            from agent.chat_service import ask_agent_with_progress
            with st.status("Agent 正在执行", expanded=True) as status:
                st.caption(f"运行 ID：{identity}")
                for event in ask_agent_with_progress(query, mode=mode, run_id=identity, resume=resume):
                    st.write(f"**{event.title}** · {event.detail}")
                    if event.state is not None:
                        snapshot = public_state(event.state)
                        run["state"] = snapshot
                        run["steps"].append({"title": event.title, "detail": event.detail, "state": snapshot})
                        remember(run)
                        with output.container():
                            render_overview(snapshot)
                status.update(label="运行结束", state="complete", expanded=False)
        except Exception as exc:
            run["error"] = f"运行中断（{type(exc).__name__}）。可通过运行 ID 恢复已保存的自主检查点。"
        remember(run)
        st.rerun()

if st.session_state.runs:
    ids = list(reversed(st.session_state.runs))
    labels = {identity: st.session_state.runs[identity]["label"] for identity in ids}
    selected = st.selectbox("本次会话的运行记录（最多 10 条）", ids, key="selected_run", format_func=labels.__getitem__)
    run = st.session_state.runs[selected]
    if run["demo"]:
        st.info("演示记录 · 合成证据与预设步骤，没有调用模型，不计入真实性能评测。", icon=":material/info:")
    if run["error"]:
        st.error(run["error"])
    st.caption(f"运行 ID：{run['id']}")
    steps = run["steps"]
    if steps:
        selected_step = st.select_slider("执行回放", options=list(range(len(steps))), value=len(steps)-1, format_func=lambda i: f"{i+1:02d} · {steps[i]['title']}", key=f"replay-{selected}")
        state = steps[selected_step]["state"]
        st.caption(steps[selected_step]["detail"])
    else:
        state = run["state"]
    render_overview(state)
    render_details(state, selected)
    with st.container(horizontal=True):
        st.download_button("导出运行记录", json.dumps(run, ensure_ascii=False, indent=2), file_name=f"agent-{selected}.json", mime="application/json", icon=":material/download:")
        st.download_button("导出最终回答", run["state"].get("report", ""), file_name=f"answer-{selected}.md", mime="text/markdown")
    st.caption("导出包含问题、证据和公开执行记录，不包含模型内部推理或历史记忆。")
else:
    with st.container(border=True):
        st.markdown("### 让每一步研究都可检查")
        st.write("运行后，这里会展示流程图、预算用量、研究计划、工具轨迹、证据与审核结果。")
        st.caption("想先了解界面？点击侧栏的「体验演示记录」。")
