# Documentation

## STAIR: section retrieval from the table of contents

The current line of work. Start with the results.

- [SearchTome v1 results](searchtome-v1-results.md): the frozen test, per-book
  values, cost and limits.
- [Fusion results](searchtome-v1-fusion-results.md): the hybrid of dense retrieval,
  the STAIR selector and BM25 against retrieval without STAIR.
- [Protocol](searchtome-v1-protocol.md) (frozen): task, data, baselines, metrics and
  the readings fixed in advance.
- [Phase 2 addendum](searchtome-v1-phase2-addendum.md) (frozen): the per-book
  training recipe, declared deviations, the development log and the test plan.
- [Phase 3 addendum](searchtome-v1-phase3-addendum.md) (frozen): the fusion plan,
  its development results and the test criteria.
- [Dataset card](../datasets/searchtome-v1/README.md) and
  [configuration](../configs/searchtome-v1.json).
- Artifacts, each with a hash manifest and a verifier:
  [STAIR and baselines](benchmarks/searchtome-v1/README.md) (per-question rows of
  every run, training logs) and [fusion](benchmarks/searchtome-v1-fusion/README.md)
  (fused rows of both splits).

## Engine: document store and HTTP API

- [Engine overview and reference](engine/README.md): quick start, features, API,
  optional model routing, development and limits.
- [Architecture](engine/architecture.md), [operations](engine/operations.md) and
  [agent integration](engine/agent-integration.md).
- [Local Qwen3-4B through Ollama](engine/local-ollama.md).
- Releases: [v0.3.0](engine/releases/v0.3.0.md) with its
  [upgrade guide](engine/upgrade-v03.md), [v0.2.0](engine/releases/v0.2.0.md) with
  its [upgrade guide](engine/upgrade-v02.md), and the
  [v0.1 validation record](engine/validation.md).

## Earlier experiments

Paragraph retrieval, abstention and answer-support verification, measured before the
project returned to STAIR's task. None promoted a model. The
[research log](research-log.md) summarizes each one.

| Experiment | Protocol | Results |
|---|---|---|
| Support v3 | [protocol](support-v3-protocol.md), [order addendum](support-v3-order-addendum.md) | [results](support-v3-results.md) |
| Support v2 | [protocol](support-v2-protocol.md) | [results](support-v2-results.md) |
| Support v1 | [protocol](support-v1-protocol.md) | [results](support-v1-results.md) |
| Abstention v3 | [protocol](abstention-v3-protocol.md) | [results](abstention-v3-results.md) |
| Navigation v2 | [protocol](navigation-v2-protocol.md) | [results](navigation-v2-results.md) |
| Long manuals v1 | [protocol](long-manuals-v1-protocol.md) | [results](long-manuals-v1-results.md) |
| Cross-encoder CV v1 | [protocol](cross-encoder-cv-v1-protocol.md) | [results](cross-encoder-cv-v1-results.md) |
| Candidate scoring v1 | [protocol](candidate-scoring-v1-protocol.md) | [results](candidate-scoring-v1-results.md) |
| Routing v2 | [protocol](routing-v2-experiment.md), [original plan](routing-v2-plan.md), [diagnostic protocol](routing-v2-diagnostic-protocol.md) | [results](routing-v2-results.md), [diagnostics](routing-v2-diagnostics.md) |
| Routing v1 | [recipe](qwen3-fine-tuning.md), [evaluation workflow](llm-evaluation.md) | [evaluation history](evaluation.md), [error audit](qwen3-error-analysis.md) |

These documents stay at their published paths. Four protocols are pinned by path and
SHA-256 in the verification manifests under `benchmarks/`, and the verifiers fail
if they move or change.

## Artifacts

[`benchmarks/`](benchmarks/) holds the per-question results, model and data
manifests and reproduction guides published with each experiment, including
[SearchTome v1](benchmarks/searchtome-v1/README.md) and its
[fusion](benchmarks/searchtome-v1-fusion/README.md).
