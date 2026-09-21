# Lane Legal Machine-Provisional Implementation Plan

1. Add tests and a deterministic machine-screening tool that selects exact split counts without touching authoritative human columns.
2. Add tests and model-runner adapters for CLRNet-R18 and UFLD-R18, including pinned repository/checkpoint provenance and generic prediction JSONL output.
3. Run both models on the selected 1,000 images with frozen thresholds.
4. Add tests and a machine agreement/fusion tool that preserves unknown legal semantics and writes an adjudication queue.
5. Add tests and a separate provisional release validator that cannot be confused with the human release gate.
6. Generate the provisional manifest, reports, and receipt; document reproduction commands.
7. Run compile checks, focused tests, the full suite, live artifact validation, and provenance checks.

