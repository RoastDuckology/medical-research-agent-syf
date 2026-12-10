# Release Verification

This release separates transport correctness, UI behavior and real-model quality.

## Automated coverage

- Existing Agent, tool, retrieval, evidence and LLM transport unit tests.
- Synthetic workbench retrieval and input validation tests.
- Live API consent, origin and missing-credential guards.
- Real local HTTP provider, worker subprocess, Chroma, fixed LangGraph and validated report integration.
- Worker termination and lock release after timeout or cancellation.
- Public result projection excludes raw runtime messages and upstream errors.
- Browser checks at 1440, 390 and 320 pixel widths: citations, charts, downloads, library,
  history, no-evidence results and horizontal overflow.

Run these from the release repository:

```text
python -m pytest tests -q
python -m evaluation.evaluate_evidence_protocol
python scripts/audit_release.py
python scripts/check_web_demo.py --channel chrome
```

Start `python -m web_demo --port 8767` before browser checks. Playwright is an optional test dependency.
The release audit scans current publishable files and reachable Git history for common credential patterns
and developer-specific paths. It does not prove the absence of all sensitive information.

## Not established by these checks

- Real DeepSeek / third-party gateway availability, compatibility, billing or answer quality.
- Current live arXiv / GitHub network reliability.
- Cloud deployment, internet authentication or multi-user isolation across server processes.
- A statistically valid scientific question-answering accuracy score.

The integration provider is scripted, not a real LLM. No private API key is needed for these tests.
Run `python app.py --check-api` after configuring your own credentials, then inspect a real research run.
