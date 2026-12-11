# Improvement Plan

This plan follows the Phase 0 audit and keeps the existing Agent, CLI, and Web Research Studio entry points compatible.

## Phase 1: Evaluation Protocol

1. Remove expected labels from execution inputs and offline runtime traces.
2. Keep ground-truth fields in the scoring layer only.
3. Separate execution success, routing correctness, tool execution, answer-term coverage, citation binding, and semantic verification.
4. Add regression tests proving that changing `expected_tool`, `answerable`, or answer labels does not change the executed state.
5. Add a versioned result envelope with commit, dataset, corpus, model, embedding, retrieval, tool mode, and evaluation mode metadata.

## Phase 2: Runtime and Retrieval Reliability

1. Normalize tool results into one status envelope across fixed and autonomous modes.
2. Add explicit run statuses and budget accounting for retries, replans, revisions, and verification.
3. Add incremental index manifests with document fingerprints, chunk IDs, embedding configuration, and atomic update behavior.
4. Add regression coverage for modified, deleted, renamed, and partially failed index inputs.
5. Preserve degraded evidence separately from valid research evidence.

## Phase 3: Evidence Verification

1. Introduce a pluggable claim-evidence verifier interface.
2. Start with deterministic citation and source checks.
3. Add optional model-based semantic verification using only the selected evidence packet.
4. Represent unsupported and conflicting claims explicitly.
5. Bound revision and retrieval loops with the existing runtime budget.

## Phase 4: Agent Decision Quality

1. Unify routing output across Fixed, ReAct, and Planned modes.
2. Validate planned task IDs, dependency graphs, and task state transitions in code.
3. Compare modes under the same model, corpus, tools, and budget.
4. Record tool selection, latency, retries, token usage, and failure causes separately.

## Phase 5: Reproducible Delivery

1. Verify demo, test, and core dependency sets in clean environments.
2. Add CI checks for compilation, offline tests, evidence protocol regressions, and release hygiene.
3. Keep API-backed evaluations opt-in and clearly labeled.
4. Remove nested repository copies, generated indexes, local checkpoints, and secrets before release commits.

