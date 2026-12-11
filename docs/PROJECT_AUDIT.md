# Project Audit

## Scope

This audit records the Phase 0 baseline for the Medical AI Research Assistant Agent repository. It focuses on execution paths, evaluation trustworthiness, evidence handling, retrieval consistency, and reproducibility.

Audit commit: `6208c38`

## Working Tree

- The public repository is on `main` and tracks `origin/main`.
- The public repository has an untracked nested directory named `medical-research-agent-syf/`. It appears to be another repository copy and must not be included in a public commit.
- `.env` is not tracked. `.env.example` is tracked.
- No existing tracked interview-oriented documentation was found after the previous cleanup.

## Baseline Verification

Commands run:

```text
python -m compileall -q agent brief config context evidence evaluation frontend llm memory rag tools web_demo
pytest -q --ignore=medical-research-agent-syf tests/test_loader.py tests/test_splitter.py tests/test_retriever.py tests/test_research_tools.py tests/test_llm.py
```

Results:

- Python compilation passed.
- Targeted baseline: 18 passed, 2 failed.
- The two failures occur when Chroma initializes its local HNSW backend because `hnswlib` is missing from the active interpreter.
- A full `pytest -q` run is currently invalid because the untracked nested copy creates duplicate test-module collection conflicts. It also exposes the missing `langgraph-checkpoint-sqlite` package in the active interpreter.
- The declared test requirements already include `langgraph-checkpoint-sqlite` and the Windows-specific `chroma-hnswlib` dependency. The current environment has not been provisioned from those requirements.

## Confirmed Findings

| ID | Area | Finding | Priority | Status |
|---|---|---|---|---|
| AUD-001 | Evaluation | `evaluation/evaluate_end_to_end.py::_offline_answer` previously read `expected_tool` and appended it to the recorded reasoning trace. | P0 | Resolved in current follow-up |
| AUD-002 | Evaluation | Workflow scoring compares runtime routing with expected tools, but the planner-only path previously assigned tool-call success and task completion without executing tools. | P0 | Resolved in current follow-up |
| AUD-003 | Evaluation | Several metrics are lexical proxies. They are named as coverage or matching metrics in code, but historical result documents still contain broad `N/A` and semantic-quality language that needs a single result protocol. | P1 | Open |
| AUD-004 | Evidence | Structured evidence IDs, source metadata, hashes, and citation binding already exist. A pluggable deterministic claim-evidence verifier is now present; semantic verification remains separate. | P0 | Partially resolved |
| AUD-005 | Evidence | The reflection path records semantic verification status, but the current protocol needs explicit `supported`, `contradicted`, `insufficient`, `not_evaluated`, and `verification_error` states. | P0 | Open |
| AUD-006 | Agent modes | Fixed, ReAct, and Planned paths share some state and tooling, but routing, planning dependencies, and autonomous execution are implemented in separate paths that need a common result contract. | P1 | Open |
| AUD-007 | Retrieval | The pipeline already combines dense and lexical retrieval and supports reranking. Source-slot synchronization now removes deleted or obsolete chunks; atomic manifest commits still require follow-up work. | P1 | Partially resolved |
| AUD-008 | Runtime | Tool traces now reuse the shared execution envelope in the standard research node; degraded-result semantics still need end-to-end validation. | P1 | Partially resolved |
| AUD-009 | Reproducibility | The repository declares the required checkpoint and HNSW dependencies, but the active environment does not have them installed. Relative data paths are now project-rooted; environment setup must still be separated from code failures. | P1 | Partially resolved |
| AUD-010 | Release hygiene | The nested untracked repository copy can break test discovery and could be accidentally staged from the public repository directory. | P0 | Open |

## Existing Strengths

- The LangGraph graph has explicit planner, memory, research, report, and reflection stages.
- The autonomous path has bounded budgets, runtime events, SQLite checkpoint support, and resumable execution.
- Evidence records retain source identity and citation binding information instead of returning only plain text.
- The RAG layer already exposes dense, lexical, fusion, reranking, and index-building components.
- Offline, recorded, and real-model execution are represented as separate modes in the codebase, although their result metadata still needs normalization.

## Phase 0 Boundary

The Phase 0 audit added this document and the improvement plan. The first evaluation-protocol follow-up removes execution-time reads of `expected_tool` and `answerable`, marks offline external tool execution as not executed, and adds regression coverage. No Agent runtime, RAG algorithm, or dependency file was changed.
