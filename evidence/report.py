"""Validate citations against the exact selected context and render trusted locators."""

from __future__ import annotations

import hashlib
import html
import re
from urllib.parse import urlparse

from pydantic import ValidationError

from evidence.schema import ReportDraft


def evidence_from_context(built) -> dict[str, dict]:
    """Snapshot visible packets, not all retrieved documents or their full text."""
    records = {}
    for packet in built.packets:
        if packet.source_type not in {"rag_evidence", "external_result"}:
            continue
        meta = packet.metadata
        identifier = meta.get("evidence_id")
        if not identifier or f"evidence_id: {identifier}" not in packet.content:
            continue
        records[identifier] = {
            "evidence_id": identifier, "source_id": meta.get("source_id", ""),
            "visible_text": packet.content,
            "visible_sha256": hashlib.sha256(packet.content.encode()).hexdigest(),
            "source_type": meta.get("document_type") or meta.get("type") or packet.source_type,
            "filename": meta.get("filename") or meta.get("source") or "",
            "title": meta.get("title") or meta.get("name") or "",
            "page_start": meta.get("page_start"), "page_end": meta.get("page_end"),
            "heading_path": meta.get("heading_path", ""),
            "url": meta.get("abs_url") or meta.get("pdf_url") or meta.get("url") or meta.get("html_url") or "",
        }
    return records


def validate_report(text: str, evidence: dict[str, dict]) -> tuple[ReportDraft | None, dict]:
    issues = []
    try:
        draft = ReportDraft.model_validate_json(text)
    except (ValidationError, ValueError, TypeError):
        return None, _result(["invalid_report_schema"], 0, 0)
    citation_count = 0
    for index, claim in enumerate(draft.claims):
        for citation in claim.citations:
            citation_count += 1
            record = evidence.get(citation.evidence_id)
            if record is None:
                issues.append(f"claim_{index + 1}:unknown_evidence")
                continue
            visible = record["visible_text"]
            if hashlib.sha256(visible.encode()).hexdigest() != record["visible_sha256"]:
                issues.append(f"claim_{index + 1}:evidence_snapshot_changed")
            if _normalized(citation.quote) not in _normalized(visible):
                issues.append(f"claim_{index + 1}:quote_not_in_visible_evidence")
    return draft, _result(issues, len(draft.claims), citation_count)


def _normalized(value: str) -> str:
    # Permit PDF whitespace differences; preserve wording, case and negation.
    return " ".join(value.split())


def _result(issues: list[str], claims: int, citations: int) -> dict:
    return {"protocol": "evidence_v1", "passed": not issues, "issues": issues,
            "claim_count": claims, "citation_count": citations,
            "checks": ["report_schema", "visible_evidence_ids", "verbatim_quotes", "snapshot_integrity"],
            "semantic_status": "not_evaluated"}


def _text(value) -> str:
    value = html.escape(str(value)).replace("\n", " ")
    return re.sub(r"([\\`*_[\]<>])", r"\\\1", value)


def render_report(draft: ReportDraft, evidence: dict[str, dict]) -> str:
    """Only render validated drafts; all locators originate from stored evidence."""
    _, validation = validate_report(draft.model_dump_json(), evidence)
    if not validation["passed"]:
        raise ValueError("Cannot render a report with invalid evidence bindings")
    labels = {"fact": "事实陈述", "inference": "推断", "proposal": "建议"}
    lines = ["### 结论", ""]
    for claim in draft.claims:
        lines.append(f"- **{labels[claim.kind]}**：{_text(claim.text)}")
        for citation in claim.citations:
            record = evidence[citation.evidence_id]
            filename = html.escape(str(record["filename"])).replace("`", "&#96;").replace("\n", " ")
            locator = f"file: `{filename}`" if filename else _text(record["title"])
            if record.get("page_start") is not None:
                locator += f"; page: {_text(record['page_start'])}"
            if record.get("heading_path"):
                locator += f"; heading_path: {_text(record['heading_path'])}"
            url = record.get("url", "")
            try:
                parsed = urlparse(url)
                valid_url = parsed.scheme in {"http", "https"} and parsed.netloc and not parsed.username
            except ValueError:
                valid_url = False
            if valid_url:
                locator += f"; Source: {_text(url)}"
            lines.append(f"  - [{_text(citation.evidence_id)}] 证据：{_text(citation.quote)}")
            lines.append(f"  - 来源：{locator}; type: {_text(record['source_type'])}")
        if claim.uncertainty:
            lines.append(f"  - 不确定性：{_text(claim.uncertainty)}")
    if not draft.claims:
        lines.append("当前证据不足以支持事实性结论。")
    lines.extend(["", "### 信息不足与限制", ""])
    lines.extend(f"- {_text(item)}" for item in draft.limitations)
    lines.append("- 引用存在和摘录匹配仅通过程序校验，不代表结论已获人工事实核验。")
    if draft.next_steps:
        lines.extend(["", "### 后续工作", "", *[f"- {_text(item)}" for item in draft.next_steps]])
    return "\n".join(lines) + "\n"
