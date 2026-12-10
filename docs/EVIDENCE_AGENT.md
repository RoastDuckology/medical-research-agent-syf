# Evidence-Aware Research Agent

本轮在现有科研 Agent 上增加证据输出契约和统一模型请求层，没有引入新框架。

## 为什么做这次改造

原有系统能规划、调用工具、生成报告并进行模型审核，但“报告包含一个文件名”不足以证明引用正确。
现在将两个问题分开处理：引用是否存在且摘录确实可见，由程序判断；摘录是否支持结论，由模型审核并保留人工复核边界。

```mermaid
flowchart LR
    A[Existing tools / RAG] --> B[Selected context packets]
    B --> C[Visible evidence snapshot]
    C --> D[JSON report draft]
    D --> E{Schema / ID / quote checks}
    E -->|invalid, budget available| D
    E -->|invalid, budget exhausted| F[Explicit failure]
    E -->|valid| G[Deterministic Markdown renderer]
    G --> H[Model review in autonomous mode]
    H --> I[Answer with validation status]
```

## 实现与边界

| 模块 | 职责 |
| --- | --- |
| `llm/client.py` | 共享 Chat Completions HTTP 请求、重试、模型回退、完成状态检查和逐次用量记录。 |
| `llm/deepseek.py` / `llm/tool_chat.py` | 保留文本和原生工具调用接口，使用同一个 transport；不要求上层更换框架。 |
| `evidence/schema.py` | Pydantic 约束 fact / inference / proposal、证据 ID、原文摘录和不确定性。 |
| `evidence/report.py` | 只接受当前可见证据；校验 ID、摘录和快照哈希；从证据记录渲染文件名、页码、URL。 |
| `context/builder.py` | 在预算选择和压缩过程中保留证据标识，供快照与输出校验使用。 |
| `agent/autonomy/graph.py` | 在已有 draft 节点校验，复用修订预算；有效草稿再进入 review。 |
| `agent/autonomy/runner.py` | checkpoint 保存报告契约、可见证据和修订状态；运行记录附请求统计。 |
| `agent/nodes/report_node.py` | fixed 模式执行同一报告契约和确定性校验；模型失败仍明确降级。 |

没有新增 graph 节点；已有 plan/decide/tool/draft/review/finalize 拓扑保持。报告契约属于生成边界，校验和渲染是普通函数，便于单独测试。

## 运行

使用现有 Python 环境及 requirements，不需要安装新依赖。以下命令在项目根目录执行。

```powershell
python -m evaluation.evaluate_evidence_protocol
python -m pytest tests/test_evidence.py tests/test_evidence_workflow.py tests/test_llm_client.py -q
```

第一条命令默认写入被忽略的 `data/runs/evidence-demo/`。仓库内的 `examples/evidence_protocol/` 是同一脚本生成的纯合成展示资料。

真实模型演示（会消耗配置供应商的 API 用量，本文不代表已经执行）：

```powershell
$env:REPORT_PROTOCOL = "evidence_v1"
python app.py --mode planned --query "总结近期双目实验进展，逐条列出证据与限制"
```

比较旧报告路径时设 `REPORT_PROTOCOL=legacy`。不要将历史 v1/v2 评测数字与本协议的结果直接混合。
旧 checkpoint 未记录报告协议时沿用 legacy；新 checkpoint 持久化本次协议，恢复不会因为环境变量变化而换协议。

## 请求计数与用量

- 每次 HTTP 请求独立记录 requested_model、actual_model、请求 ID、状态、耗时、finish_reason 和 usage。
- 重试和模型回退都经过原有请求预算回调，不能绕过总调用上限。
- 某次请求缺少 usage 时，总用量为 null；另有 known_total_tokens 与 unknown_total_tokens_requests。
- actual_model 缺失时不将请求模型冒充实际模型；响应截断不能当成完整报告成功。
- 请求日志不保存 prompt、API Key、响应正文或模型推理文本。协议需要的推理字段只保留在私有会话消息中。
- fixed 的统计覆盖报告模型请求；日报内部生成等其他路径不宣称获得全流程覆盖。scripted demo 的模型步数不代表 HTTP 请求数。

## 引用校验与语义校验

程序校验能发现：不存在的 ID、引错来源、编造摘录、未引用的事实、缺少不确定性的推断，以及被改变的可见文本快照。
模型无法通过额外 JSON 字段自行指定可信 URL 或页码；这些 locator 来自原始证据元数据。

但“引用了原文”不等于“原文支持结论”。例如，原文说“尚未测量性能”，模型却据此说“性能已被证明”，引用仍可能在结构上合法。
测试集特意保留这个反例，程序返回 semantic_status=not_evaluated；自主模式中的语义审核也只是模型判断，不是人工真值。

自主模式最多按 AGENT_MAX_REVISIONS 修复（默认一次），修复与后续审核共享请求预算。失败草稿不展示，不能靠另一次模型的 accept 绕过确定性校验。
failed fixed/autonomous 运行均不写入交互记忆。成功运行保存的依然是交互摘要，尚未实现经过人工确认的事实库。

## 如何理解展示结果

`data/eval/evidence_protocol_cases_v1.json` 含 10 个合成探针。结果说明程序行为是否符合预期，不是论文基准，不是医疗正确性或“幻觉下降率”。
其中语义反例预期通过结构校验，明确展示程序的边界；测试集没有伪造人工语义标注。

脚本另执行一条真实 LangGraph 路径：工具返回合成资料 -> 脚本模型给出不存在的 ID -> 程序拒绝 -> 脚本模型修复 -> 脚本审核接受。
这验证运行时控制流，不证明真实模型一定会修复成功。

下一步需要在冻结的公开/合成科研问题集上，固定模型与检索配置，测量真实模型的引用支持率、拒答、修复成功率和延迟。
当前跨模式检索配置尚不完全相同；本轮没有宣称完成全部公平消融、完整请求 tokenizer 预算或索引版本管理。
