"""Citation attacks and provenance tests, not a semantic quality benchmark."""

import hashlib
import json

import pytest

from context.builder import ContextBuilder
from evidence.report import evidence_from_context, render_report, validate_report
from evidence.schema import report_instructions


TEXT = "The synthetic baseline uses stereo input. No clinical performance has been measured."


def records():
    return {"E-one": {"evidence_id": "E-one", "source_id": "one", "visible_text": TEXT,
                      "visible_sha256": hashlib.sha256(TEXT.encode()).hexdigest(),
                      "filename": "synthetic.md", "title": "", "source_type": "daily_log",
                      "page_start": None, "heading_path": "", "url": ""}}


def draft(identifier="E-one", quote="The synthetic baseline uses stereo input.", text="Uses stereo input."):
    return {"claims": [{"kind": "fact", "text": text,
                        "citations": [{"evidence_id": identifier, "quote": quote}]}],
            "limitations": ["Synthetic data only."]}


@pytest.mark.parametrize("payload,issue", [
    (draft(identifier="E-invented"), "unknown_evidence"),
    (draft(quote="Clinical accuracy is 99 percent."), "quote_not_in_visible_evidence"),
    ({"claims": [{"kind": "fact", "text": "unsupported", "citations": []}], "limitations": []}, "invalid_report_schema"),
    ({"claims": [], "limitations": []}, "invalid_report_schema"),
])
def test_invalid_bindings_are_rejected(payload, issue):
    _, result = validate_report(json.dumps(payload), records())
    assert not result["passed"]
    assert any(issue in item for item in result["issues"])


def test_known_id_with_wrong_source_quote_is_rejected():
    evidence = records()
    evidence["E-two"] = {**evidence["E-one"], "visible_text": "A different abstract about motion.",
                         "visible_sha256": hashlib.sha256(b"A different abstract about motion.").hexdigest()}
    _, result = validate_report(json.dumps(draft(identifier="E-two")), evidence)
    assert not result["passed"]


def test_snapshot_mutation_is_detected():
    evidence = records()
    evidence["E-one"]["visible_text"] += " New statement."
    _, result = validate_report(json.dumps(draft()), evidence)
    assert not result["passed"]
    assert any("snapshot" in issue for issue in result["issues"])


def test_valid_citation_does_not_imply_semantic_correctness():
    # The quote exists but does NOT support the claim. A semantic reviewer must reject it.
    parsed, result = validate_report(json.dumps(draft(text="Clinical performance is proven.")), records())
    assert result["passed"]
    assert result["semantic_status"] == "not_evaluated"
    assert "人工事实核验" in render_report(parsed, records())


def test_renderer_uses_canonical_locator_and_refuses_invalid_draft():
    parsed, _ = validate_report(json.dumps(draft()), records())
    report = render_report(parsed, records())
    assert "file: `synthetic.md`" in report
    assert "E-one" in report
    parsed.claims[0].citations[0].evidence_id = "invented"
    with pytest.raises(ValueError):
        render_report(parsed, records())


def test_only_visible_context_can_be_cited():
    state = {"query": "Summarize baseline", "retrieved_documents": [
        {"filename": "long.md", "content": "baseline " * 3000 + "Hidden sentence at the end.", "score": 0.9}
    ]}
    built = ContextBuilder(1800).build(state, output_requirements=report_instructions())
    evidence = evidence_from_context(built)
    assert evidence
    for item in evidence.values():
        assert item["visible_text"] in built.prompt
        assert "Hidden sentence at the end." not in item["visible_text"]
    identifier = next(iter(evidence))
    _, result = validate_report(json.dumps(draft(identifier, "Hidden sentence at the end.")), evidence)
    assert not result["passed"]


def test_fixed_report_contract_and_rejected_output(monkeypatch):
    from agent.nodes.report_node import report_node
    from agent.nodes.reflection_node import reflection_node
    from llm.base import BaseLLM
    monkeypatch.setenv("REPORT_PROTOCOL", "evidence_v1")
    class Model(BaseLLM):
        def generate(self, prompt):
            import re
            identifier = re.search(r"evidence_id: (E-[a-z0-9]+)", prompt).group(1)
            return json.dumps(draft(identifier, "The synthetic baseline uses stereo input."))
    monkeypatch.setattr("agent.nodes.report_node.get_llm", Model)
    state = {"query": "baseline", "retrieved_documents": [{"filename": "synthetic.md", "content": TEXT}]}
    result = report_node(state)
    assert result["citation_validation"]["passed"]
    assert result["report_draft"]["claims"]
    assert reflection_node(result)["reflection"]["semantic_verification"] == "not_evaluated_structural_checks_only"
    monkeypatch.setattr(Model, "generate", lambda self, prompt: json.dumps(draft(identifier="invented")))
    rejected = report_node(state)
    assert rejected["report_error"]
    assert "Uses stereo input" not in rejected["report"]


def test_failed_fixed_run_does_not_enter_memory(monkeypatch):
    from agent.chat_service import _save_interaction_memory
    monkeypatch.setattr("agent.chat_service.SQLiteMemoryStore", lambda: pytest.fail("must not write"))
    _save_interaction_memory({"query": "x", "reflection": {"passed": False}})
