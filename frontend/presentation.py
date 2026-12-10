"""Public run projections and an explicitly synthetic UI walkthrough."""
from copy import deepcopy

NODES = {"initialize": "开始", "plan": "规划", "decide": "决策", "tool": "工具",
         "draft": "生成", "review": "审核", "finalize": "结束",
         "planner_node": "规划", "memory_node": "检索", "research_node": "工具",
         "report_node": "生成", "reflection_node": "审核", "daily_brief_node": "日报"}


def public_state(state):
    """Exclude provider messages, private reasoning and historical memory from UI/export."""
    keys = ("query", "run_id", "execution_mode", "task_type", "plan", "report", "report_error",
            "retrieved_documents", "research_results", "reasoning_trace", "review", "reflection",
            "run_metrics", "context_summary")
    result = {key: deepcopy(state[key]) for key in keys if key in state}
    runtime = state.get("runtime", {})
    result["runtime"] = {key: deepcopy(runtime[key]) for key in (
        "limits", "llm_calls", "tool_calls", "tool_attempts", "replans", "revisions", "next", "stop_reason"
    ) if key in runtime}
    return result


def flow_dot(state):
    """Only static identifiers enter DOT, never user or model text."""
    autonomous = state.get("execution_mode") in {"react", "planned"} or bool(state.get("runtime"))
    nodes = (["initialize", "plan", "decide", "tool", "draft", "review", "finalize"] if autonomous else
             ["planner_node", "memory_node", "research_node", "report_node", "reflection_node"])
    edges = ([("initialize", "plan"), ("plan", "decide"), ("decide", "tool"), ("tool", "decide"),
              ("decide", "draft"), ("draft", "review"), ("review", "draft"), ("review", "plan"),
              ("review", "finalize")] if autonomous else list(zip(nodes, nodes[1:])))
    if state.get("execution_mode") == "react":
        nodes.remove("plan")
        edges = [(a, b) for a, b in edges if "plan" not in (a, b)]
        edges.insert(0, ("initialize", "decide"))
    if state.get("task_type") == "daily_brief":
        nodes = ["planner_node", "memory_node", "daily_brief_node", "report_node", "reflection_node"]
        edges = list(zip(nodes, nodes[1:]))
    current = state.get("runtime", {}).get("next")
    if current == "end":
        current = "finalize"
    lines = ['digraph { rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" '
             'fontname="Microsoft YaHei" fontsize=12 color="#CBD5E1" fillcolor="#F1F5F9" fontcolor="#334155"];']
    for node in nodes:
        active = ' fillcolor="#DBEAFE" color="#2563EB" penwidth=2' if node == current else ""
        lines.append(f'{node} [label="{NODES[node]}"{active}];')
    lines.extend(f'{a} -> {b} [color="#94A3B8"];' for a, b in edges)
    return "\n".join([*lines, "}"])


def demo_run():
    """An illustration, never a model measurement."""
    state = {"query": "本地记录中，StereoVLA baseline 完成验证了吗？", "run_id": "demo-synthetic",
             "execution_mode": "planned", "task_type": "research", "runtime": {
                 "llm_calls": 0, "tool_calls": 0, "next": "plan", "limits": {"llm_calls": 12, "tool_calls": 6}},
             "retrieved_documents": [], "research_results": [], "reasoning_trace": []}
    steps = []
    def save(title, detail):
        steps.append({"title": title, "detail": detail, "state": public_state(state)})
    save("开始", "演示记录：以下数据均为合成数据。")
    state["plan"] = [{"id": "t1", "question": "检索 baseline 验证状态", "sources": ["local"],
                      "depends_on": [], "completion_condition": "找到可追溯的实验记录"}]
    state["runtime"].update(llm_calls=1, next="decide")
    save("规划", "先查找实验记录，再区分已完成和待验证内容。")
    state["reasoning_trace"] = [{"action": "search_local_knowledge", "arguments": {"query": "StereoVLA baseline"},
                                "status": "success", "attempts": 1, "latency_seconds": 0.12,
                                "observation": "找到 1 条合成证据"}]
    state["retrieved_documents"] = [{"source_id": "demo-evidence-1", "filename": "synthetic_note.md",
        "source": "synthetic_note.md", "content": "合成示例：baseline 尚未完成验证，下一步是执行可复现基线实验。",
        "memory_score": 0.85}]
    state["runtime"].update(llm_calls=2, tool_calls=1, next="draft")
    save("检索", "证据已加入当前运行。")
    state["report"] = "尚未完成验证。合成记录将**可复现基线实验**列为下一步，没有给出精度结果。"
    state["runtime"].update(llm_calls=3, next="review")
    save("生成", "回答只陈述记录中有支持的内容。")
    state["review"] = {"action": "accept", "issues": [], "missing_evidence": [], "task_statuses": [
        {"id": "t1", "status": "complete", "evidence_refs": ["demo-evidence-1"]}]}
    state["reflection"] = {"passed": True, "issues": []}
    state["runtime"].update(llm_calls=4, next="end")
    save("审核", "示例审核通过；这不是一次真实模型评测。")
    return {"id": "demo-synthetic", "label": "演示 · baseline 验证", "demo": True, "steps": steps,
            "state": public_state(state), "error": ""}
