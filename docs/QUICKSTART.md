# 从配置到运行

本项目已经包含本地资料检索、外部研究工具、固定/ReAct/计划式工作流、
证据报告、有限修订、检查点与轨迹。无需另建一个 Agent 或复制调用代码。
本指南使用命令行，不要求启动浏览器。所有命令均在开发项目根目录执行。

## 1. 环境

推荐 Python 3.11 或 3.12。Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果已有可用的 `.venv`，不要重复创建。Linux 可用 `python3 -m venv .venv`，
后续将 `.\.venv\Scripts\python.exe` 替换为 `.venv/bin/python`。
首次安装依赖、下载 embedding 模型需要网络；不是仅凭 API Key 就能免除这些准备。

## 2. 配置

仅在 `.env` 不存在时创建，保留已有配置：

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

在本地 `.env` 填写以下项目，不要发到聊天或提交到 Git：

```dotenv
DEEPSEEK_API_KEY=你的密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
LLM_FALLBACK_MODELS=
REQUEST_TIMEOUT=60
AGENT_MODE=auto
REPORT_PROTOCOL=evidence_v1
```

官方地址和当前示例模型名参考 [DeepSeek 文档](https://api-docs.deepseek.com/)。
第三方 Token 应使用供应商的 **OpenAI 协议地址** 和确切模型 ID；不要填写 Anthropic
协议地址，也不要假定第三方存在官方同名模型。不同供应商的 JSON 和 Tool Calling
兼容性需要实测。进程环境变量优先于项目 `.env`；`.env.example` 不是运行配置。

`GITHUB_TOKEN` 可选；未配置时 GitHub 搜索限流更严格。资料默认来自
`data/logs/`、`data/paper_notes/` 和 `data/papers/`，也可在 `.env` 配置路径。
仅放入允许发送给 API 提供方的资料；真实问答会发送选中的资料片段。
相对数据路径以启动目录为基准，因此请始终在项目根目录运行。

## 3. 检查

```powershell
.\.venv\Scripts\python.exe app.py --check
```

此命令不访问网络、不加载 embedding、不构建向量库、不显示密钥。
检查失败返回非零退出码；没有密钥时仍可用 Mock 路径，但不算真实 API 就绪。

填好配置后，主动执行以下命令以验证模型能力：

```powershell
.\.venv\Scripts\python.exe app.py --check-api
```

最多发送三次小型付费请求，验证 JSON 响应、原生工具选择、工具结果回传。
只发送合成文字，不发送科研资料，不执行真实工具；关闭重试和备用模型，
避免把其他模型成功误判成所选模型兼容。失败不打印原始响应或密钥。
通过仅代表这些 API 能力探针成功，不保证报告质量、embedding 下载或外部搜索可用。

## 4. 使用

```powershell
.\.venv\Scripts\python.exe app.py --mode planned --query "根据本地资料总结近期研究进展，区分事实、推断和后续建议"
.\.venv\Scripts\python.exe app.py --chat
```

输入 `exit` 结束对话。首次运行会按现有入口初始化知识库。
三种执行模式是 `fixed`、`react`、`planned`；`auto` 在有凭据时选择 planned，
无凭据时选择固定路径，日报保留固定流程。这不是基于任务难度的自适应路由。
不要把 Mock 报告当作真实模型结果。完整 Agent 运行比能力探针消耗更多 token。

恢复已存在的自主模式运行：

```powershell
.\.venv\Scripts\python.exe app.py --resume --run-id 你的运行编号
```

## 5. 验证与展示

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evaluation.evaluate_evidence_protocol
```

后一个命令使用脚本化模型与合成资料，验证真实图执行中的证据绑定和修订路径，
不调用真实模型。结构探针通过不等于答案语义准确。线上质量评测需另行标注与运行。

当前未完成的增强包括：依赖强约束调度、人工确认记忆、自适应路由和完整知识库版本同步。
它们不是配置 API 后自动出现的功能，也不应写成已完成的简历成果。

## 常见故障

| 现象 | 检查方向 |
| --- | --- |
| 仍使用 Mock | 是否改的是 `.env.example`；进程中是否存在旧环境变量 |
| API 探针失败 | 供应商地址、模型权限、余额、网络、超时、JSON/工具调用兼容性 |
| 模型下载失败 | Hugging Face 网络或本地 embedding 模型路径，不是 DeepSeek Key 问题 |
| 外部搜索无结果 | arXiv/GitHub 网络、限流和关键词，不能由 LLM 探针保证 |
| 引用校验失败 | 读运行轨迹；不要关掉校验来伪装成功 |

`.gitignore` 不会自动清除已提交的密钥或历史记录。对外发布前还需单独审计。
