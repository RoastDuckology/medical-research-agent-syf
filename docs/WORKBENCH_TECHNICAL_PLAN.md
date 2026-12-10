# 技术补齐与交互工作台

## 技术判断

已有混合检索、重排、规划执行、证据协议、checkpoint 和请求预算。
下一步不重复增加相同模块，而补齐下面的执行语义。以下是计划，不是已实现成果。

| 技术缺口 | 具体改造 | 验收与消融 |
| --- | --- | --- |
| 计划依赖没有完整约束调度 | 给子任务增加状态、task_id 与 runnable 检查；工具调用绑定任务 | 依赖未完成不能执行；对比提示词约束与执行器约束 |
| 检索结果不代表证据充足 | 按任务检查覆盖度，至多一次定向补检索；最终允许拒答 | 无答案、冲突证据、跨文档任务分别测召回与拒答 |
| 引用匹配不是语义支持 | claim 级 supported/contradicted/insufficient 审查，保留人工标注 | 独立测试集测判定准确性，不能只看同模型自评分 |
| 固定 prompt 预算不等于完整请求预算 | 汇总系统提示、工具 schema、历史、证据和输出预留 | 长对话测试不超上下文；记录压缩前后信息损失 |
| 索引缺乏完整版本同步 | 文档 manifest、分块与 embedding 版本、可恢复替换与删除对账 | 修改、缩短、删除、重建中断后无陈旧结果 |
| 交互总结可能污染知识 | project_id、source refs、observed/inferred/confirmed 信任标签 | 未确认的模型总结不能升级为独立事实证据 |
| 多步执行成本缺少公平对比 | 固定模型与检索配置，分离 claim 内容评分与引用评分 | fixed/react/planned 的质量、拒答、延迟、调用成本对比 |

优先顺序：评测口径和索引一致性 → 依赖调度与证据充足性 → 人工确认记忆。
MCP 只在确有第三方客户端接入需求时增加。多 Agent 并行在任务依赖与全局预算可靠后再做。

## 本次实际落地

- 独立 `web_demo` 包；演示不使用凭据，真实模式读取 `.env` 的模型配置但不读取私人知识库。
- 6 份版本化合成资料，包含整体改善、遮挡反例、未执行对照、无答案问题等情况。
- 真正执行 SQLite FTS5 检索，而不是按照按钮返回固定页面。
- 输入约束、绑定 SQL 参数、受控目录静态服务。
- POST NDJSON 事件流，将检索、组装和校验事件与报告分开。
- 直接复用 `evidence.report.validate_report` 和 `render_report`；没有重写校验逻辑。
- 点击结论引用联动原文高亮、合成数据图表、知识库筛选、会话历史和 Markdown 导出。
- 浏览器使用 `textContent` 或 HTML 转义显示资料；不执行资料中的 HTML。

演示模式不是生产 LangGraph，也不是 LLM 生成；预编写结论随检索结果组装。
SQLite 是每次请求隔离的内存数据库，由 JSON 重建，避免共享状态和私有数据泄漏。
FTS5 只用于轻量演示，不替换生产 Chroma/BM25 检索。
前端显示真实本地运行耗时、模型调用为零，语义核验始终标为未评估。

## 开源前端调研

调研日期：2026-12-10。以 GitHub 页面为准，star 数会变化。

- [assistant-ui](https://github.com/assistant-ui/assistant-ui)：页面约 13.6k stars。
  借鉴运行状态与组件分离、工具结果作为独立内容展示的思路。
- [shadcn/ui](https://github.com/shadcn-ui/ui)：页面约 130k stars。
  借鉴可组合组件、克制的工具界面和可访问交互，而不是复制视觉模板。
- [LangChain Agent Chat UI](https://github.com/langchain-ai/agent-chat-ui)：
  页面显示已于 2026-11-03 归档；只参考执行过程和结果分开的交互，不作为新增依赖。

本次不复制上述仓库代码，也不宣称已集成其 React runtime。
当前工作台采用 ES Modules + CSS + FastAPI 静态服务，沿用 Python 本地运行方式，
不要求另外安装 Node。Lucide 图标固定为 0.468.0，附带上游 LICENSE。
没有新增另一个 Agent 框架。

## 运行

在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -m web_demo --port 8767
```

打开 `http://127.0.0.1:8767`。默认仅监听本机，首次展示自动运行不消耗 API 的演示。
Linux 使用 `.venv/bin/python -m web_demo --port 8767`。
仅演示所需依赖可用 `pip install -r requirements-demo.txt` 安装。

输入 StereoVLA、医疗视觉或世界模型问题；输入不相关主题可验证证据不足状态。
知识库页面可以导出全部 JSON。历史仅在当前标签页保存最多 20 条，可以清空。
所有数值可视化来自合成记录，不是真实模型性能，也不是实时 arXiv/GitHub 搜索。

## 真实 Agent 已接入

填写根目录 `.env` 后重启服务，选择 DeepSeek 并勾选调用确认。
服务通过独立进程调用现有 `agent.workflow.stream_updates`，不复制 Agent 逻辑。
每次运行将六份合成资料写入临时目录，使用独立 Chroma、checkpoint 和无持久化交互记忆。
真实模式支持 fixed / react / planned；模型与 embedding 使用现有配置，首次模型下载需要网络。
网页只能看到经过引用校验的结构化报告与选中证据，不返回完整 State、内部消息或原始异常。
API 配置错误、引用错误和 Mock 降级不会伪装成真实报告。
并发真实任务限制为 1，最多 300 秒，取消请求时杀死子进程并清理临时目录。
已加入请求来源检查和显式费用同意；这不是互联网多租户鉴权。
服务默认仅监听本机。多人公开部署仍需 HTTPS、账户、配额与跨进程限流，不能直接开放开发端口。

## 验证边界

`tests/test_web_live.py` 包含真实 HTTP + 独立进程 + Chroma + 固定 LangGraph +
脚本化 OpenAI 协议供应商的集成测试。它验证传输与状态链路，不验证真实 DeepSeek 质量。
ReAct/planned 的离线图测试在现有测试集中，真实模型兼容性需填入凭据后运行 `app.py --check-api`。
没有真实供应商结果时，不把“离线测试通过”写成“线上报告已验证”。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_web_demo.py -q
```

浏览器验证脚本：`scripts/check_web_demo.py`，需要另外安装 Playwright 和 Chromium。
它检查桌面/移动端、引用切换、图表像素、知识库过滤、历史、空结果与下载。
已有 Chrome 时可执行 `python scripts/check_web_demo.py --channel chrome`，无需额外下载 Chromium。
