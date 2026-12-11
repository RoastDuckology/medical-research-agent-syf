"""Tests for the pluggable claim-evidence verification boundary."""

import hashlib

from evidence.verifier import DeterministicEvidenceVerifier


def test_deterministic_verifier_reports_binding_without_semantic_claim():
    text = "Stereo input improves geometric reasoning."
    evidence = {
        "E-one": {
            "visible_text": text,
            "visible_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
    }
    result = DeterministicEvidenceVerifier().verify(
        {"citations": [{"evidence_id": "E-one", "quote": "Stereo input improves geometric reasoning."}]},
        evidence,
        "claim-1",
    )

    assert result["binding_status"] == "valid"
    assert result["status"] == "not_evaluated"
    assert result["verification_method"] == "snapshot_and_verbatim_quote"


def test_deterministic_verifier_rejects_unknown_evidence():
    result = DeterministicEvidenceVerifier().verify(
        {"citations": [{"evidence_id": "E-missing", "quote": "A quote."}]},
        {},
        "claim-1",
    )

    assert result["binding_status"] == "invalid"
    assert result["status"] == "insufficient"
    assert "unknown_evidence" in result["issues"]
