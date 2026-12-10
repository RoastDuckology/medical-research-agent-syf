"""LLM-based report node with deterministic source-aware post-processing."""

from __future__ import annotations

from typing import Any

from agent.state import ResearchState
from config.settings import get_settings
from context.builder import ContextBuilder
from llm.mock_llm import MockLLM
from llm.provider import get_llm
from llm.client import summarize_attempts
from evidence.schema import report_instructions, report_protocol
from evidence.report import evidence_from_context, render_report, validate_report


def _build_report_prompt(state: ResearchState) -> str:
    """Build a structured report-generation prompt from workflow state."""

    built_context = ContextBuilder(
        budget_tokens=get_settings().context_budget_tokens,
    ).build(state)
    return built_context.prompt


def report_node(state: ResearchState) -> dict[str, Any]:
    """Generate a research report with the configured LLM provider."""

    llm = get_llm()
    structured = report_protocol() == "evidence_v1" and not isinstance(llm, MockLLM)
    built_context = ContextBuilder(
        budget_tokens=get_settings().context_budget_tokens,
    ).build(state, output_requirements=report_instructions() if structured else None)
    prompt = built_context.prompt
    evidence = evidence_from_context(built_context)
    selected_sources = {
        "retrieved_documents": [p.metadata for p in built_context.packets if p.source_type == "rag_evidence"],
        "research_results": [p.metadata for p in built_context.packets if p.source_type == "external_result"],
    }
    def metrics():
        attempts = getattr(llm, "last_attempts", [])
        return {"llm_usage": summarize_attempts(attempts), "llm_calls": len(attempts) if hasattr(llm, "last_attempts") else None,
                "llm_telemetry_complete": hasattr(llm, "last_attempts"),
                "report_protocol": "evidence_v1" if structured else "legacy"}
    try:
        if structured:
            report = llm.generate_json(prompt)
            draft, validation = validate_report(report, evidence)
            if not validation["passed"]:
                return {"report": "### 信息不足与限制\n\n生成结果未通过引用校验，未展示未经校验的结论。",
                        "report_error": "Evidence binding validation failed", "citation_validation": validation,
                        "report_draft": {}, "evidence_records": evidence,
                        "context_summary": built_context.summary(), "run_metrics": metrics()}
            return {"report": render_report(draft, evidence), "report_draft": draft.model_dump(), "report_error": "",
                    "evidence_records": evidence, "citation_validation": validation,
                    "context_summary": built_context.summary(), "run_metrics": metrics()}
        report = llm.generate(prompt)
        return {
            "report": _append_source_appendix(report, selected_sources),
            "report_error": "", "report_draft": {}, "citation_validation": {}, "evidence_records": {},
            "context_summary": built_context.summary(),
            "run_metrics": metrics(),
        }
    except Exception as exc:
        fallback_report = MockLLM().generate_from_state(state)
        return {
            "report": _append_source_appendix(fallback_report, state),
            "report_draft": {}, "citation_validation": {}, "evidence_records": {},
            "report_error": _compact_error(str(exc)),
            "context_summary": built_context.summary(),
            "run_metrics": metrics(),
        }


def _append_source_appendix(report: str, state: ResearchState) -> str:
    """Append machine-checkable sources so reflection and QA metrics are stable."""

    lines = [report.rstrip()]
    source_lines = _source_lines(state)
    if source_lines:
        lines.extend(["", "### Sources Used", ""])
        lines.extend(source_lines)
    return "\n".join(lines).strip() + "\n"


def _source_lines(state: ResearchState) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for document in state.get("retrieved_documents", []) or []:
        line = _document_source_line(document)
        if line and line not in seen:
            lines.append(line)
            seen.add(line)
        if len(lines) >= 6:
            break

    for result in state.get("research_results", []) or []:
        line = _result_source_line(result)
        if line and line not in seen:
            lines.append(line)
            seen.add(line)
        if len(lines) >= 10:
            break
    return lines


def _document_source_line(document: dict[str, Any]) -> str:
    filename = document.get("filename") or document.get("source")
    if not filename:
        return ""
    parts = [f"- file: {filename}"]
    if document.get("document_type"):
        parts.append(f"type: {document['document_type']}")
    if document.get("page_start"):
        page = document["page_start"]
        page_end = document.get("page_end")
        parts.append(f"page: {page}-{page_end}" if page_end and page_end != page else f"page: {page}")
    if document.get("heading_path"):
        parts.append(f"heading_path: {document['heading_path']}")
    if document.get("abs_url"):
        parts.append(f"Source: {document['abs_url']}")
    elif document.get("pdf_url"):
        parts.append(f"Source: {document['pdf_url']}")
    return "; ".join(parts)


def _result_source_line(result: dict[str, Any]) -> str:
    url = result.get("url") or result.get("html_url") or result.get("output_path")
    if not url:
        return ""
    title = result.get("title") or result.get("name") or result.get("type", "external_result")
    return f"- external: {title}; Source: {url}"


def _compact_error(error: str, max_chars: int = 360) -> str:
    normalized = " ".join(error.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."
