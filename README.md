# Medical AI Research Assistant Agent

**Evidence-first research, from source material to a traceable report.**

面向医疗 AI / 计算机视觉研究的个人科研助手。基于 LangGraph 组织研究流程，
融合本地资料检索、arXiv / GitHub 搜索和 OpenAI 协议兼容的 DeepSeek 模型。
不是自动科研系统，也不用于临床诊断或医疗决策。

![Research Studio：合成数据演示的真实截图](docs/screenshots/research-studio.png)

## Try It Locally

Python 3.11–3.12 recommended. Windows PowerShell:

```powershell
git clone https://github.com/RoastDuckology/medical-research-agent-syf.git
cd medical-research-agent-syf
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m web_demo --port 8767
```

打开 **http://127.0.0.1:8767**。已有 `.env` 时不要覆盖。
Linux/macOS 将 Python 路径替换为 `.venv/bin/python`。
纯演示只需安装 `requirements-demo.txt`，不需要密钥或 embedding 下载。

| 模式 | 实际行为 |
| --- | --- |
| 演示 | SQLite FTS5 检索六份合成资料，组装预编写结论，复用真实引用校验器；不调用 LLM |
| DeepSeek | 独立进程运行现有 LangGraph / Chroma / Tools / LLM，每次使用隔离的合成资料索引 |

首次打开自动展示一个**免费合成案例**，不自动调用真实 API。
网页包含结论—来源关系图、引用原文高亮、合成实验图表、知识库浏览、执行事件、
会话历史和 Markdown 下载。它不是预渲染截图。

## Configure DeepSeek

仅在本地 `.env` 填入配置，不要提交密钥：

```dotenv
DEEPSEEK_API_KEY=your-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
LLM_FALLBACK_MODELS=
```

第三方服务必须使用供应商的 **OpenAI 协议 URL 与确切模型名称**；并非所有兼容服务都支持工具调用。
配置后重启服务，选择网页中的 DeepSeek，勾选费用与数据发送确认，再开始研究。
真实运行会发送问题、选中的合成资料和外部搜索结果给模型服务商。

```powershell
.\.venv\Scripts\python.exe app.py --check
.\.venv\Scripts\python.exe app.py --check-api
.\.venv\Scripts\python.exe app.py --mode planned --query "总结本地 StereoVLA 实验记录，并说明证据限制"
```

`--check` 不访问网络。`--check-api` 最多发送三次小型付费请求，测试 JSON 和原生工具调用。
真实 API 的兼容性、余额、可用性和答案质量需要使用者实际验证。

## Engineering Highlights

- **Bounded Agent execution**：fixed / react / planned 三种模式，有限重规划、修订、调用预算与无进展保护。
- **Retrieval**：Markdown / PDF、Chroma、稠密与词法检索融合、可选 CrossEncoder。
- **Evidence protocol**：结构化 claims，引用 ID、可见证据快照、逐字摘录校验与来源渲染。
- **Recovery and observability**：CLI 自主运行有 SQLite checkpoint、执行轨迹和请求级 token 用量；未知用量不伪装成零。
- **LLM transport**：统一文本生成 / Tool Calling 调用层、有限重试、显式模型回退与脱敏错误。
- **Web isolation**：每次真实网页运行使用独立进程和临时数据目录，单任务并发、300 秒总超时，断连或取消时终止进程。

默认公开配置使用 `hash` embedding，适合无需下载模型的运行验证，**不是神经语义 embedding**。
需要语义检索时将 `EMBEDDING_MODEL` 改为 `BAAI/bge-small-zh-v1.5` 或兼容本地模型。
首次下载需要网络；修改 embedding 后必须重建对应索引。

## Architecture

```text
Research Studio / CLI
        |
        +-- Synthetic demo -> SQLite FTS5 -> authored claims
        |
        +-- Live web worker / CLI -> existing LangGraph Workflow
                                      |
                       Local RAG + Research Tool Registry
                                      |
                             LLM structured draft
                                      |
                   Evidence binding checks + bounded review
                                      |
                        Report + selected evidence + events
```

网页仅投影报告、证据和公开执行事件；不把完整 State、私有模型消息或原始供应商异常返回浏览器。
网页临时 checkpoint 会随任务清理，不提供跨网页会话的断点恢复；CLI 保留持久化恢复能力。

- [Agent 架构](AUTONOMOUS_AGENT.md)
- [证据协议与限制](docs/EVIDENCE_AGENT.md)
- [工作台设计、技术路线与开源参考](docs/WORKBENCH_TECHNICAL_PLAN.md)
- [面试讲解](docs/INTERVIEW_GUIDE.md)
- [移动端截图](docs/screenshots/research-studio-mobile.png)

## Verification

```powershell
python -m pip install -r requirements-test.txt
python -m pytest tests -q
python -m evaluation.evaluate_evidence_protocol
```

测试包含真实 HTTP → 子进程 → Chroma → 固定 LangGraph → 脚本化供应商 → 证据报告的集成链路。
另有自主图与修订测试。**脚本化供应商通过，不代表真实 DeepSeek 质量通过。**
结构探针不等于语义正确率；引用原文存在也不等于原文支持结论。
浏览器验收脚本：`python scripts/check_web_demo.py --channel chrome`，需另装 Playwright。

## Project Structure

```text
agent/          LangGraph state, nodes, autonomous runtime
rag/            loaders, chunking, embeddings, retrieval
tools/          registry, arXiv and GitHub adapters
llm/            provider, transport, diagnostics
evidence/       claim schema, binding checks, rendering
context/        context packets and budget selection
memory/         local interaction memory
web_demo/       isolated web service, worker, UI, synthetic corpus
tests/          deterministic tests and integration tests
evaluation/     evaluation entry points
```

## Safety and Deployment

默认只监听 `127.0.0.1`，适合本地体验与面试演示。代码公开不等于服务已上线。
**不要直接把此开发服务暴露到公网**：多人部署还需 HTTPS、账户鉴权、全局费用额度、
跨进程限流及数据保留策略。当前来源检查和单进程锁不替代这些措施。
项目不附带 API Key、真实实验日志、患者数据、生产向量库或开发机运行记录。
详见 [SECURITY.md](SECURITY.md)。

## Future Work

依赖约束任务调度、证据充分性检查、版本化索引同步、人工确认记忆，以及公平的模式消融评测。
这些是未来计划，不是当前系统已完成的能力。
