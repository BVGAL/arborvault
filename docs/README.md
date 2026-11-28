# Documentation

## Results

- [STAIR against keyword and dense retrieval](searchtome-v1-results.md)
- [The hybrid: STAIR added to dense and keyword retrieval](searchtome-v1-fusion-results.md)

Both can be recomputed from the published per-question results:
[STAIR and baselines](benchmarks/searchtome-v1/README.md),
[hybrid](benchmarks/searchtome-v1-fusion/README.md).

## How the test was fixed in advance

Each document was frozen before its test was scored and has not changed since.

- [Protocol](searchtome-v1-protocol.md): task, data, baselines and metrics.
- [Training addendum](searchtome-v1-phase2-addendum.md): the per-book training recipe.
- [Fusion addendum](searchtome-v1-phase3-addendum.md): the hybrid and its criteria.
- [Dataset card](../datasets/searchtome-v1/README.md) and configurations:
  [`searchtome-v1.json`](../configs/searchtome-v1.json),
  [`searchtome-v1-fusion.json`](../configs/searchtome-v1-fusion.json).

## Engine

The document store and HTTP API: [overview and reference](engine/README.md),
[architecture](engine/architecture.md), [operations](engine/operations.md),
[agent integration](engine/agent-integration.md),
[local model through Ollama](engine/local-ollama.md), and the releases
[v1.0.0](engine/releases/v1.0.0.md), [v0.3.0](engine/releases/v0.3.0.md) and
[v0.2.0](engine/releases/v0.2.0.md).

## Earlier experiments

Work that came before the STAIR line (paragraph retrieval, abstention, answer
support) is summarized in the [research log](research-log.md), which links the
protocols and results. Those files stay at their published paths because verification
manifests under `benchmarks/` pin some of them by path and hash.
