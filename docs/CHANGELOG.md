# Changelog

## Unreleased

- Added the Phase 0 project audit and staged improvement plan.
- Removed ground-truth label reads from the deterministic end-to-end execution path.
- Marked planned-but-unexecuted offline external tools as `not_executed` instead of successful calls.
- Added regression tests for execution/evaluation separation.
- Kept the planner-only workflow evaluator separate from downstream tool execution metrics.
- Added a pluggable deterministic claim-evidence verifier; valid citation bindings remain explicitly `not_evaluated` for semantic support.
- Reused the shared tool execution envelope in the standard research node so fixed and autonomous traces expose compatible status fields.
- Made Chroma indexing synchronize deleted and modified source slots instead of only appending or replacing individual chunks.
- Anchored relative data paths to the project root and added validation for core resource limits.
- Added a normalized `run_status` for fixed and autonomous workflow results.
