# 分层自主科研 Agent

本轮升级保留固定 LangGraph 工作流作为 baseline，新增 `react` 和 `planned`
两个模式。模型决定检索问题、信息源及是否继续；程序校验参数、控制预算及结束条件。
日报仍走原来的固定流程，不开放给自主循环作为写文件工具。

## 成熟实现参考

- [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)：
  显式状态图结合动态模型决策；使用原生 StateGraph，而不是过时的 create_react_agent 包装器。
- [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)：
  使用官方 SQLite checkpointer，以 thread_id 保存节点状态；交互记忆与执行检查点分别存储。
- [DeepSeek Tool Calls](https://api-docs.deepseek.com/guides/tool_calls/)：
  原生 function schema、assistant tool_calls 和 tool_call_id 结果回传；不解析自然语言行动指令。
- [Sentence Transformers Retrieve & Re-rank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)：
  召回候选后可用真实 CrossEncoder 重排；保留词法重排作轻量基线。

## 执行路径

```text
initialize -> plan -> decide <-> tool
                         |
                       draft -> review -> finalize
                                  |  |
                                  |  +-> draft (最多一次修正)
                                  +----> plan (最多一次重规划)
```

`react` 跳过结构化规划，也不执行重规划；仍保留预算和答案检查。
`planned` 生成最多三个带依赖和完成条件的任务，检查节点返回逐任务状态和证据 ID。
依赖在计划输出时验证为前向无环序列，执行顺序由模型遵循计划，最终检查核验任务状态。
这不是分布式多 Agent 或并行任务调度器。

工具：

| 工具 | 参数 | 行为 |
|---|---|---|
| search_local_knowledge | query, source_type, paper_id | Dense/BM25 候选融合、可选重排，返回来源 ID |
| read_source_context | source_id | 只读取本轮已检索来源的相邻块，不能传任意文件路径 |
| search_arxiv | query | 外部论文元数据搜索 |
| search_github | query | 外部仓库搜索 |

工具结果区分 `success / empty / transient_error / permanent_error`，并记录真实尝试次数。
非法参数和重复请求不执行工具，但消耗动作预算。网络重试最多两次尝试；401/403等永久错误不重试。
模型每次 HTTP 请求（包括重试）消耗模型预算；失败请求也记录耗时。
模型输出无效结构会明确降级，不假装自主执行成功。

## 运行

### 交互实验台

```powershell
python -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1
```

界面支持模式选择、节点进度、预算可视化、执行回放、计划/工具/证据/审核浏览、
检查点恢复与结果导出。先点击「体验演示记录」即可在不调用 API 的情况下体验。
安装和环境要求见 [前端说明](frontend/README.md)。

### 命令行

```powershell
python app.py --mode fixed --query "总结当前 StereoVLA 实验进度"
python app.py --mode react --query "查找 StereoVLA 相关论文和开源代码"
python app.py --mode planned --run-id research-demo-01 --query "根据本地实验记录比较 StereoVLA 与 LeWM 的接口条件和缺失验证"
python app.py --resume --run-id research-demo-01
```

默认 `AGENT_MODE=auto`：有凭据时研究问题进入 planned，无凭据时使用固定流程。
可设置 `AGENT_MODE=fixed` 恢复原来行为。Streamlit 通过原 chat_service 同样获得新模式和节点进度。
显式 react/planned 没有有效模型时返回清晰的未验证/拒答状态。
所有模式仍需要先构建知识库；`app.py` 仅在空库时构建，已有库更新使用 `python -m rag.indexer`。

默认预算：6 次工具动作、12 次模型 HTTP 请求、1 次重规划、1 次修正、3 次连续无新证据、180 秒。
时间限制是协作式：节点边界检查并限制网络超时；不能强制中断正在加载的本地模型。
恢复沿用原预算和截止时间，过期后停止并报告限制，不自动重置预算。

`data/runs/checkpoints.sqlite3` 保存执行状态；`data/runs/<run-id>.json` 保存操作事件、计数、耗时和终止原因。
中断时记录运行 ID；未指定 ID 时程序生成 ID。完成节点后的恢复不重复执行该节点。
如果进程在工具已返回但节点尚未提交检查点时崩溃，工具可能被重放；工具白名单均为读取操作，
这里不承诺 exactly-once 执行。同一 run_id 不支持多进程同时执行。
交互记忆按非空 run_id 唯一约束去重，完成任务重复恢复不会重复写入。

## 检索升级

- 自主模式默认 RRF 融合，`AGENT_RETRIEVAL_FUSION=weighted` 可作消融。
- 默认轻量词法重排；`AGENT_RERANKER=cross_encoder` 启用真正的模型重排。
- `RERANKER_MODEL=BAAI/bge-reranker-base` 为默认可配置模型，需要 sentence-transformers 和可用 Torch。
- CrossEncoder 错误会作为工具失败返回，不悄悄用词法分数冒充模型结果。
- PDF 查询可按 arXiv ID 过滤；实验日志查询保留时间衰减，论文机制查询不默认惩罚旧论文。
- 扩展阅读当前限于同页、同章节、块编号相邻的片段，不包含 OCR、图表解析和跨页父文档解析。

## 验证与评测

### Windows 运行库修复（2026-11-04）

后续排查确认，本机 `System32/msvcp140.dll` 和 `vcruntime140.dll` 实际为
14.16.27033.0，而注册的运行库版本更高。移除 Conda PATH 后仍复现 `c10.dll / WinError 1114`；
临时加载较新的微软 DLL 后，同一个 `.venv` 中 Torch 导入和张量运算成功。
已使用数字签名有效的 [微软官方 x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
修复运行库，两个系统 DLL 现为 14.51.36247.0。原 `.venv` 的 Torch 2.13.0+cpu、
Sentence Transformers 5.6.1 导入已通过；Chroma 默认原生后端在临时库写入、查询也已通过。
安装器返回 3010：安装成功，但需要用户方便时重启 Windows 完成全部替换；未自动重启。
同时为原 `.venv` 补装本轮新增的 SQLite checkpointer、Graphviz 和测试用 chroma-hnswlib。
修复后在原 `.venv` 中运行完整测试：75 passed。用户命令
`python app.py --mode fixed --query "总结当前 StereoVLA 实验进度"` 已正常退出，
真实 BGE 模型加载及原知识库检索成功；该次远程模型请求超时，回答为明确标注的
MockLLM fallback。这属于独立的网络/服务问题，不能算作真实模型回答验证通过。
下文的 Torch/Chroma 故障记录描述修复前的状态，SegmentAPI 仍保留为显式兼容选项。

2026-11-04 本机验证：独立 Python 3.10 环境中 **71 项测试通过**，包括真实 Chroma
临时库检索、LangGraph 状态流、SQLite 中断恢复、预算限制、重规划和指标修正。
测试版本：LangGraph 1.2.19、langgraph-checkpoint-sqlite 3.1.3、Chroma 1.5.9。
Windows 测试显式使用 SegmentAPI 和 chroma-hnswlib 0.7.6；默认 Rust 后端在本机写入时
发生 native access violation。该兼容选项参考 [Chroma 项目问题记录](https://github.com/chroma-core/chroma/issues/5937)，
并已在本机临时库验证，不代表已确定底层系统故障原因。

真实配置模型另完成一次合成笔记验证：6 次模型 HTTP 请求、2 次工具调用、约 24 秒，
规划、检索、补充读取、生成、审核均完成，审核结果 accept。它不是研究质量基准。
保存后的在线烟雾测试脚本也成功退出：6 次模型请求、3 次工具调用、约 24 秒，
到达工具预算后完成生成和审核；同一问题的行动次数会随模型输出变化。
可复现命令（会调用真实 API，使用合成资料和临时 Hash 向量库）：

```powershell
.\.venv_agent\Scripts\python.exe scripts/smoke_autonomous.py
```

应用需要该 Windows 兼容路径时，先安装 `chroma-hnswlib==0.7.6`，显式设置
`CHROMA_API_IMPL=chromadb.api.segment.SegmentAPI`，指定新的 `VECTOR_DB_PATH` 并重新索引。
不要直接对现有生产集合切换实现；本轮没有迁移原知识库。

修复前原 `.venv` 存在 Torch DLL 导入故障。也可用独立轻量环境运行确定性测试：

```powershell
py -3.10 -m venv .venv_agent
.\.venv_agent\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv_agent\Scripts\python.exe -m pytest tests -q
```

测试使用 Hash Embeddings、临时记忆库、临时向量库及脚本化模型，覆盖真实 LangGraph 状态流与 SQLite 恢复。
它们验证执行逻辑，不证明在线模型自主研究质量或 CrossEncoder 模型收益。
轻量环境不含语义 Embedding/CrossEncoder/Streamlit 依赖；实际应用还需要完整 requirements.txt 与可工作的 ML 运行时。
不要用 Hash Embedding 打开由 BGE 构建的生产集合；实验应使用独立 VECTOR_DB_PATH。

在线对照（会调用配置模型）：

```powershell
python -m evaluation.evaluate_agent_modes --limit 5 --recorded-tools --output evaluation/agent_modes_v2.json
```

此命令隔离历史记忆、健康状态和检查点，比较固定、ReAct、规划式 ReAct。
Recorded 仅固定外部工具，不模拟 LLM，也不保证答案确定性。
固定基线与自主模式的检索配置不同，该对照衡量整套系统差异；要归因于单个组件，应另做检索消融。
历史评测 JSON 保留不改；新指标版本为 2.0：

- Hit@K 是问题级命中；Recall@K 只有显式 `relevant_evidence` 标注时才计算。
- OOD 不进入 ID Hit/MRR 的均值；PDF 页码命中必须同时满足来源约束。
- answer_term_coverage 等明确是关键词代理指标，不等同人工正确率。
- 旧可信度脚本不再将生成答案作为证据；效率脚本对没有真实计数的固定路径返回 N/A。
- 人工引用支持标签仍需真实审查，不由模型测试自动填充。

当前检查节点属于模型审查，不能证明事实正确；未通过验证的自主运行不会写入交互事实记忆。
没有增加逐结论引用协议，沿用现有来源格式；来源附录只选取进入本次构建上下文的来源。
