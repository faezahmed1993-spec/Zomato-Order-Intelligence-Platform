# Decision records and risk register

## Decision 001 — Deterministic local fallback
- Context: no paid API or account-gated service is required.
- Decision: use a deterministic local baseline for support answers.
- Consequence: reproducible offline execution; less fluent than an instruction-tuned LLM.

## Decision 002 — Shared feature builder
- Context: training-serving skew risk.
- Decision: persist `build_features` as the first pipeline step.
- Consequence: feature transformations and training frequency counts travel with the model.

## Decision 003 — Cost-based cancellation threshold
- Context: false negatives and false positives have different operational costs.
- Decision: select the threshold from out-of-fold training predictions.
- Consequence: threshold is not tuned on the test set.

## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Synthetic-to-real distribution shift | High | High | Monitor drift and validate on production-like data |
| City-level performance differences | Medium | High | Fairness reporting and human review |
| Unsupported policy response | Medium | High | Retrieval threshold and refusal fallback |
