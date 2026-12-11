"""Pluggable claim-evidence verification contracts."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Any


class EvidenceVerifier(ABC):
    """Interface for deterministic or model-assisted claim verification."""

    name = "base"

    @abstractmethod
    def verify(self, claim: dict[str, Any], evidence: dict[str, dict[str, Any]], claim_id: str) -> dict[str, Any]:
        """Return a normalized verification result for one claim."""


class DeterministicEvidenceVerifier(EvidenceVerifier):
    """Check IDs, snapshots, and verbatim quotes without judging meaning."""

    name = "deterministic_binding"

    def verify(self, claim: dict[str, Any], evidence: dict[str, dict[str, Any]], claim_id: str) -> dict[str, Any]:
        citations = claim.get("citations", []) or []
        issues: list[str] = []
        evidence_ids = [str(item.get("evidence_id", "")) for item in citations]
        for citation in citations:
            evidence_id = citation.get("evidence_id", "")
            record = evidence.get(evidence_id)
            if record is None:
                issues.append("unknown_evidence")
                continue
            visible = str(record.get("visible_text", ""))
            if hashlib.sha256(visible.encode()).hexdigest() != record.get("visible_sha256"):
                issues.append("evidence_snapshot_changed")
            if _normalized(citation.get("quote", "")) not in _normalized(visible):
                issues.append("quote_not_in_visible_evidence")
        return {
            "claim_id": claim_id,
            "evidence_ids": evidence_ids,
            "status": "not_evaluated" if not issues else "insufficient",
            "binding_status": "valid" if not issues else "invalid",
            "reason": "verbatim citation binding passed" if not issues else "; ".join(sorted(set(issues))),
            "verifier": self.name,
            "verification_method": "snapshot_and_verbatim_quote",
            "issues": issues,
        }


def _normalized(value: str) -> str:
    return " ".join(str(value).split())

