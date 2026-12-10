# Security Notes

The Research Studio server binds to loopback by default. It is not a multi-user public hosting service.
Do not expose it publicly without authentication, HTTPS, global spending limits and cross-process rate limiting.

Live web requests require explicit cost consent and same-origin headers. They run in a subprocess with an
isolated synthetic corpus, temporary vector database and checkpoint directory. A single live request may run
at a time in this server process, with a 300-second deadline. Disconnects terminate the worker. Browser
history is session-scoped; use the clear-history control before sharing a machine.

Only public node events and validated report/evidence fields are returned; raw model messages and upstream
errors are not exposed. This is not a guarantee of semantic correctness. An API provider will receive the
question, selected synthetic evidence and any external search results used by the live workflow.

This repository is prepared for public demonstration.

- Do not commit `.env` or `.streamlit/secrets.toml`.
- Do not commit API keys, access tokens, private logs, patient data, or internal project notes.
- Demo files under `data/demo_logs/` and `examples/demo_reports/` are synthetic.
- Local ChromaDB files under `data/vector_db/` are ignored and should be rebuilt locally.

If a credential is committed by mistake, rotate it immediately from the provider console and remove it from Git history before publishing.
