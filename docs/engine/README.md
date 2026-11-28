# The ArborVault engine: document store and HTTP API

The engine stores document hierarchies in PostgreSQL and returns source-backed
sections through a small HTTP API that any agent or RAG pipeline can call. Its
default retrieval (`/query`) matches titles and excerpts lexically: on the
SearchTome v1 test the unchanged engine scores Recall@1 0.218 against 0.609 for
BM25 over section content ([results](../searchtome-v1-results.md)). The methods
measured in this repository run in an [optional section ranker](#optional-section-ranker),
a separate service that is off by default; a document can also get its own
[STAIR selector](#per-document-stair-selector).

**Status: v1.0. The engine is still a research preview: it has had no production
security assessment.** It is not a drop-in Qdrant replacement. See the
[v1.0.0 release notes](releases/v1.0.0.md); coming from 0.3 there is no database
change. Older records: [v0.3 upgrade instructions](upgrade-v03.md) and the
historical [v0.1 validation record](validation.md).

## Quick start

Requires Docker with Compose v2. Run from this repository:

```sh
python scripts/configure.py
docker compose up --build -d
curl http://localhost:8000/readyz
```

The configuration script generates database passwords in ignored `.env`, API credential
hashes in ignored `.secrets/keys.json` and a bearer token in `.arborvault-demo-token`.
It never prints secret values. Load that token into your client environment as
`ARBORVAULT_API_KEY`. Existing v0.1 users must follow the upgrade guide before starting.
The API binds only to `127.0.0.1`; PostgreSQL and the parser have no published ports.
Interactive API documentation: <http://localhost:8000/docs>.

```sh
curl -X POST 'http://localhost:8000/v1/namespaces/demo/documents?filename=guide.md&source_key=guide&title=Demo%20guide' \
  -H "Authorization: Bearer $ARBORVAULT_API_KEY" \
  -H 'Content-Type: application/octet-stream' --data-binary @examples/guide.md

curl 'http://localhost:8000/v1/namespaces/demo/query' \
  -H "Authorization: Bearer $ARBORVAULT_API_KEY" -H 'Content-Type: application/json' \
  -d '{"query":"How long are backups retained?","k":3}'
```

These are POSIX shell examples. On Windows, use `curl.exe` and the appropriate environment
variable syntax, or run `python examples/agent_client.py` after setting the key.

## Included

- FastAPI, versioned HTTP routes, generated OpenAPI, bearer authentication.
- Tenant derived from the credential, namespace allowlists, document ACLs with stable
  subjects, separate read/write/delete permissions, hot credential revocation and request quotas.
- Markdown heading trees (including fenced-code handling), UTF-8 text, HTML headings,
  DOCX headings/tables, PDF page extraction. PDFs are page trees, not inferred chapters;
  scanned pages support Tesseract OCR (`auto`, `always`, `off`). DOCX tables follow paragraphs and lose original placement.
- PostgreSQL adjacency tree, materialized title paths, scoped foreign keys, GIN full-text
  index, immutable retained revisions, atomic upserts and idempotent unchanged uploads.
- Numbered checksum-verified migrations, PostgreSQL Row-Level Security and a restricted
  runtime role; historical tree reads, cursor pagination and consistent retrieval snapshots.
- Disposable parser workers with deadlines/resource limits, in a separate no-egress
  container without database credentials when using Compose; backup/restore verification.
- Lazy PostgreSQL beam navigation, optional Ollama/OpenAI-compatible selector, validated node IDs, lexical fallback,
  query trace, source locator, digest and revision with every result.
- An optional [section ranker](#optional-section-ranker) for one document: dense
  retrieval, BM25 and a reader model in a separate service, with an optional
  per-document STAIR selector.
- A frozen [public-document dataset](../../datasets/public-docs-v1/README.md), PostgreSQL-backed
  comparison, synthetic smoke fixtures, regression tests and PostgreSQL CI.
- A [routing training dataset](../../datasets/routing-bootstrap-v1/README.md), optional LoRA recipe,
  bounded Ollama evaluation and guarded base/fine-tuned [comparison workflow](../llm-evaluation.md).
- A separate [QASPER routing v2 dataset](../../datasets/qasper-routing-v2/README.md), heading-first
  Python navigation engine, constrained candidate selection, two-seed Qwen3 training and
  a [document-scoped experiment protocol](../routing-v2-experiment.md). This experimental
  engine does not automatically replace the existing HTTP API's navigation path.
- Apache-2.0 license for original code, documentation and synthetic fixtures.

## API

Every data route starts with `/v1/namespaces/{namespace}` and needs `Authorization: Bearer …`.
Clients cannot choose their tenant in a request body or a header.

| Method and suffix | Behavior |
| --- | --- |
| `POST /documents` | Raw file; `filename`, `source_key`, `title`; optional `source_uri`, `visibility=private`, `ocr_mode=auto` |
| `GET /documents?limit=100&cursor=…` | Current documents; follow `next_cursor` until null |
| `GET /documents/{id}/revisions` | Retained revisions, descending; supports limit/cursor |
| `GET /documents/{id}/tree?revision=1&limit=500` | Historical/current tree; follow `next_cursor` until null |
| `GET /documents/{id}/acl`, `PUT /documents/{id}/acl` | Owner or scoped `manage_acl` administrator; read/write/delete subject lists |
| `DELETE /documents/{id}` | Permanently delete document and every retained revision |
| `POST /query` | `{ "query": "…", "k": 5, "mode": "auto" }` |

Modes: `auto` navigates then fills with lexical hits on route failure/insufficient results;
`navigation` disables fallback; `lexical` is an ablation. Scores are ranking heuristics,
not calibrated probabilities; scores from different methods are not directly comparable.
An empty response means no hit was found, not a proof that the corpus cannot answer.
No answer generator is included: agents receive untrusted source text and citations.

Uploads sharing a `(tenant, namespace, source_key)` update the same document. Unchanged
bytes and metadata keep the revision; changes append a new revision atomically. Node IDs
are revision-specific and previous content remains readable until the document is deleted.
Deleting and re-ingesting a source creates a new document ID so old citations never silently
resolve to new content. Source URIs are metadata and are never fetched.

## Optional model routing

Local title/excerpt matching is the default and has limited synonym understanding.
For local Qwen3-4B without a cloud subscription, use the explicit `qwen3:4b-q4_K_M` tag and
`python scripts/configure_ollama.py --local --docker-client`. See the
[installation and reproducible benchmark guide](local-ollama.md). The generic `qwen3:4b`
tag can identify a different variant, so published runs record the actual model digest.

For Ollama Cloud, run `python scripts/configure_ollama.py --model gpt-oss:20b` locally.
It prompts for the key without displaying it and writes only ignored `.env` settings.
Restart the API to opt into sending authorized candidate excerpts to the provider.
The native adapter uses `SELECTOR_PROVIDER=ollama` and `https://ollama.com/api`.
Call/output caps and provider failures are recorded by the evaluation runner. Cloud
inference and user-run fine-tuning are separate operations; no paid job starts during setup.

Alternatively set `SELECTOR_URL` to an OpenAI-compatible **base URL ending in `/v1`**, `SELECTOR_MODEL`,
and `SELECTOR_API_KEY` in the server environment. The adapter calls `/chat/completions`.
Queries, titles and short excerpts will be sent to that provider; this is explicitly opt-in.
Responses must contain only a JSON array of supplied node IDs. Unknown IDs, invalid JSON,
timeouts and request failures trigger lexical fallback in `auto` mode.
This adapter is not a fine-tuned STAIR model. Use a trusted provider endpoint.

## Optional section ranker

`POST /v1/namespaces/{namespace}/documents/{document_id}/query` with
`{"query": "...", "k": 5}` ranks the sections of one document. The engine does not
rank them itself: it asks a separate ranker service, which is off by default.

The service combines dense retrieval (`Qwen/Qwen3-Embedding-0.6B`), BM25 and a reader
model (`Alibaba-NLP/gte-reranker-modernbert-base`) that reads the question with the
text of the proposed sections. On SearchTome v1 development questions this pipeline
puts the right section first for 0.874 of the questions; that is a development
value, not a test result. It reads about a hundred passages per question, so it
needs a GPU to answer in seconds.

```sh
docker compose --profile ranker up --build -d
# with an NVIDIA GPU:
docker compose -f compose.yaml -f compose.gpu.yaml --profile ranker up --build -d
# in .env: RANKER_URL=http://ranker:8002, then restart the API
```

- The engine sends the sections of a document version to the ranker the first time
  it is asked about it; the ranker keeps that index in memory and drops the oldest
  ones (`RANKER_INDEXES`). An index is derived data and is rebuilt on demand.
- The ranker holds document text in memory. It sits on an internal network and
  accepts only requests that carry `RANKER_TOKEN`, a secret of at least 24 random
  characters that it shares with the API. `scripts/configure.py` writes one into a
  new `.env`; add it by hand to an older one. Without it the ranker does not start,
  and neither does an API that has `RANKER_URL` set.
- If the ranker is unreachable or answers nonsense, the endpoint falls back to
  keyword search inside the document and says so (`fallback_reason: ranker_error`).
  Without `RANKER_URL` it answers 501.
- Hits use `method: "ranker"`; their score is the reader's score, not comparable
  with the scores of `/query`.
- The trace names the sources that proposed sections, for example
  `"sources": ["dense", "bm25"]`.
- The image is about 9 GB and downloads its models on first start (2 GB, and 3.5 GB
  more for the selector's base model). It was built and run by hand on one machine
  with an 8 GB GPU: about 1 second per question on a 12-section document, 16 seconds
  without the GPU. It is not exercised in CI.

### Per-document STAIR selector

A document can also get its own STAIR selector: a small language model
(`Qwen/Qwen3-1.7B`) fine-tuned on that one document, which reads the question and
the table of contents and names a section. For a prepared document it joins dense
retrieval and BM25 as a third source (`"sources": ["dense", "stair", "bm25"]`);
every other document is ranked as before.

```sh
export ARBORVAULT_API_KEY=...   # a credential that can read the document
docker compose -f compose.yaml -f compose.gpu.yaml --profile ranker run --rm \
  -e ARBORVAULT_API_KEY ranker \
  arborvault-prepare --engine http://api:8000 --namespace demo --document <id>
```

The command reads the sections from the engine
(`GET /v1/namespaces/{namespace}/documents/{document_id}/sections`), writes training
questions from their text, trains a LoRA adapter and stores it in the adapters
volume under the key of that document version. The ranker uses it from the next
question on.

What it is worth, on SearchTome v1 development questions (not a test result):

- With the reader on, nothing measurable: 0.875 with the selector among the sources,
  0.874 without. With the reader off (`RANKER_READER=off`) the fused ranking rises
  from 0.777 to 0.804. Both pairs use selectors trained on the benchmark's own
  training questions.
- The command has no such questions and writes its own from the text. That path was
  run on two books (34 and 8 sections, 94 and 86 questions). The selector alone put
  the right section first for 0.72 and 0.74 of the questions, against 0.83 and 0.60
  for the benchmark-trained one; fused without the reader 0.88 and 0.76, against
  0.85 and 0.73 without the selector. With the reader, measured on the first book
  only, 0.97 either way. Two books do not separate these numbers.
- A larger question writer did not help. With `Qwen/Qwen3-8B` loaded in 4 bits
  (a variant the command does not offer) the selector alone scored 0.76 and 0.65
  on the same two books: −0.03 on average (95% interval −0.13 to +0.06), at four
  times the writing time.
- On an 8 GB laptop GPU, preparing that book took 29 minutes (`--token-budget 1000`)
  and the selector adds 0.7 seconds per question.

- A new version of the document is a new key: it is ranked without the selector
  until the command runs again.
- The table of contents must fit the model's training window (2,048 tokens with the
  question; the longest SearchTome book, 121 sections, uses about 1,500).
- After a restart, the first question about a prepared document also loads the
  selector's base model: about a minute on that machine, then about a second.
- Training needs a CUDA GPU and should not share it with a ranker that is answering:
  on a small GPU, `docker compose stop ranker` first and start it again afterwards.

## Development and evaluation

```sh
python -m venv .venv
# Activate .venv for your shell
pip install -c constraints.txt -e '.[dev,ocr]'
pytest
ruff check .
python -m arborvault.evaluate --output reports/smoke.json
python -m arborvault.dataset datasets/public-docs-v1
# Actual dense embedding baseline (downloads model weights on first run):
pip install -c constraints.txt -e '.[eval]'
python -m arborvault.evaluate --dense --output reports/dense.json
# With EVAL_DATABASE_URL pointing to a migrated disposable database's runtime role:
python -m arborvault.benchmark datasets/public-docs-v1 --split dev --dense --output reports/dev.json
```

In the synthetic runner, without `--dense`, the vector baseline uses TF-IDF cosine and is labeled as
lexical, not semantic embeddings. With `--dense`, FastEmbed runs MiniLM embeddings and
exact cosine search over fixed-size chunks. This compares the retrieval stage of vector
RAG, not end-to-end answer quality or Qdrant deployment performance. See
[evaluation](../evaluation.md) for metrics, corpus alignment, controls and limitations.
The public-docs runner uses the actual PostgreSQL implementation and identical section
units/context budgets for all methods. Its 60 questions are assistant-authored drafts
awaiting independent human review; see the dataset card before interpreting results.
`constraints.txt` records the Linux package versions used for the test/evaluation
run; it is a version constraint file, not a hash-verified lockfile. Update it deliberately
and rerun tests/audit when upgrading dependencies.

Set `TEST_DATABASE_URL` to an **isolated disposable PostgreSQL database** to run integration
tests as well. CI supplies one automatically. Those tests create and remove their own
random tenant data. Schema initialization is a separate command:
`python -m arborvault.migrate` using an administrator `DATABASE_URL`. Compose also provisions
the non-owner runtime role before starting the API. See [operations](operations.md).

To run every test in isolated Linux containers, including PostgreSQL:
`docker compose -f compose.test.yaml up --build --abort-on-container-exit --exit-code-from tests`.
Then `docker compose -f compose.test.yaml down` removes the test containers.

## Architecture and limits

See [architecture](architecture.md), [security](../../SECURITY.md) and
[Agent integration](agent-integration.md). The memory store exists only for tests/evaluation;
the deployed server requires PostgreSQL and valid credentials and fails closed otherwise.

Default parsing budgets: 25 MB request body, 20 million extracted characters, 50,000 nodes
per document and 2,000 PDF pages. These are configurable deployment budgets, not throughput
guarantees; CPU, memory and time limits can reject a complex file earlier. OCR is installed
in the Compose parser; native installations also need Tesseract language packs.
Navigation loads up to 160 candidates per level, depth 12, beam width 4. Large sibling sets
are shortlisted by lexical routing-summary score in PostgreSQL; there is no 10,000-node
corpus cutoff. This shortlist can miss semantic matches. Default summaries are extractive,
not learned. There is no streaming ingestion, shared quota across replicas, automatic memory consolidation,
or cross-document answer reasoning. Local subprocess parsing is weaker isolation
than the provided Compose service. Retained history increases storage use; DELETE purges all
revisions. Use a gateway with TLS and shared quotas for a multi-instance deployment.

## Engine roadmap

1. Validate on independently reviewed agent workloads and publish retrieval/abstention measurements.
2. Add durable ingestion jobs, shared resource quotas and broader scale measurements.
3. Exercise the section ranker in CI and measure it on questions written by people.
4. Expand independently reviewed routing data and unseen corpora before further Qwen3
   fine-tuning. The first measured adapter is experimental; weights are not hosted on Hugging Face.

The limits of the retrieval method itself are in the
[main README](../../README.md#limits).
