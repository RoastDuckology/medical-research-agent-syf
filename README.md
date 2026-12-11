# Medical AI Research Assistant Agent

**Evidence-first research workspace for medical AI and computer vision.**

面向研究人员的科研助手：从个人资料和论文中检索证据，调用 arXiv / GitHub 研究工具，
再生成带有来源绑定的结构化研究报告。

[![Tests](https://github.com/RoastDuckology/medical-research-agent-syf/actions/workflows/tests.yml/badge.svg)](https://github.com/RoastDuckology/medical-research-agent-syf/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Workflow-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)

## Try the Research Studio

克隆仓库并启动本地工作台，面试官无需先配置 API 就可以体验完整演示：

```powershell
git clone https://github.com/RoastDuckology/medical-research-agent-syf.git
cd medical-research-agent-syf
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m web_demo --port 8767
```

打开 [http://127.0.0.1:8767](http://127.0.0.1:8767)。首页会自动运行一组合成科研资料案例，展示：

- 研究问题与案例入口；
- SQLite FTS5 知识库检索；
- 结论—来源 Provenance Map；
- 引用原文高亮和实验指标图表；
- LangGraph 执行事件；
- 证据浏览、运行历史和 Markdown 报告下载。

![Research Studio](docs/screenshots/research-studio.png)

演示资料围绕 Stereo Vision、Medical Vision 和 World Model 构造，包含正向结果、遮挡反例和证据不足场景。
它们用于展示系统交互与证据协议，不需要密钥，也不会访问本地私人资料。

## Run the Real Agent

安装完整依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

在项目根目录 `.env` 中填入模型服务配置：

```dotenv
DEEPSEEK_API_KEY=your-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
LLM_FALLBACK_MODELS=
```

第三方服务使用其 OpenAI 协议地址和确切模型名称。配置后重新启动工作台，切换到 DeepSeek，
确认调用后即可运行真实 LangGraph Agent。

```powershell
.\.venv\Scripts\python.exe app.py --check
.\.venv\Scripts\python.exe app.py --check-api
.\.venv\Scripts\python.exe -m web_demo --port 8767
```

工作台的 DeepSeek 模式会调用现有 LangGraph、本地 RAG、Research Tool Registry 和证据报告层；
前端只接收公开执行事件、已选证据和校验后的报告。

## What It Demonstrates

### Agent workflow

固定研究流程、ReAct 和计划式执行均由 LangGraph StateGraph 组织，支持有限重规划、报告修订、
调用预算、超时、重复动作保护和 SQLite checkpoint 恢复。

### Hybrid research retrieval

Markdown / PDF loader、文本切分、Chroma 向量检索、BM25 词法检索、RRF 融合、查询扩展和可选 CrossEncoder 重排共同构成研究资料检索链路。

### Tool calling

统一 Tool Interface 和 Registry 管理 arXiv、GitHub 以及本地知识库工具。外部搜索结果会带有来源元数据，
并进入同一份上下文和报告证据协议。

### Evidence-aware reports

报告由结构化 claims、citation、quote、uncertainty、limitations 和 next steps 组成。程序会校验：

1. 引用的 evidence ID 是否存在；
2. quote 是否来自模型实际可见的证据片段；
3. 证据快照是否发生变化；
4. 通过校验的引用如何渲染为来源。

这让报告可以从结论跳回原文，而不是只返回一段无法追溯的聊天文本。

### LLM transport and observability

文本生成与 Native Tool Calling 共用 HTTP transport，记录实际模型、请求 ID、finish reason、重试、
延迟和 token usage，并支持显式模型回退。运行轨迹记录节点、工具动作、预算消耗和报告校验结果。

## Architecture

```text
Research Studio / CLI
          |
          +-- Demo mode -> SQLite FTS5 -> synthetic evidence report
          |
          +-- Live mode -> isolated worker -> LangGraph Workflow
                                      |
                         Planner / Memory / RAG / Research
                                      |
                              Tool Registry
                            /       |       \\
                       Chroma    arXiv    GitHub
                                      |
                            Context + Evidence IDs
                                      |
                             DeepSeek structured draft
                                      |
                         Binding checks + bounded review
                                      |
                         Report + sources + run events
```

代码入口：

```text
agent/          State、LangGraph workflow、autonomous runtime
rag/            Loader、splitter、embedding、Chroma、retriever
tools/          Tool interface、registry、arXiv、GitHub
llm/            Provider、HTTP transport、diagnostics
evidence/       Claim schema、citation binding、report renderer
context/        Context packet、预算选择和压缩
memory/         SQLite interaction memory
web_demo/       Research Studio、合成语料、隔离 live worker
evaluation/     RAG、workflow、evidence 和模式评测入口
tests/          单元、集成和浏览器相关契约测试
```

## Verification

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m evaluation.evaluate_evidence_protocol
.\.venv\Scripts\python.exe scripts/audit_release.py
```

当前测试覆盖本地 HTTP → 隔离进程 → Chroma → LangGraph → 脚本化 OpenAI 协议服务 → 证据报告的集成链路，
以及 worker 超时清理、请求来源检查、报告投影、引用校验和浏览器交互。
运行 `scripts/check_web_demo.py --channel chrome` 可验收桌面、手机和窄屏布局。

脚本化供应商用于验证工程链路；配置真实 API 后，`app.py --check-api` 用合成请求检查 JSON 和工具调用能力。

## Project Notes

- [Agent 架构与执行模式](AUTONOMOUS_AGENT.md)
- [Evidence protocol](docs/EVIDENCE_AGENT.md)
- [Research Studio 技术路线](docs/WORKBENCH_TECHNICAL_PLAN.md)
- [发布验证记录](docs/RELEASE_VERIFICATION.md)
- [面试讲解](docs/INTERVIEW_GUIDE.md)
- [安全与部署说明](SECURITY.md)

默认演示使用 `hash` embedding，因此启动快且不依赖模型下载；切换为 `BAAI/bge-small-zh-v1.5` 可启用语义 embedding。
修改 embedding 后请使用新的向量目录重建索引。

## Roadmap

- 证据充分性与冲突证据判断；
- 依赖约束任务调度和受控并行；
- 版本化知识库同步；
- 人工确认后的长期研究记忆；
- 有标注数据支撑的模式消融评测；
- 需要时接入 MCP 互操作层。

## License

MIT
