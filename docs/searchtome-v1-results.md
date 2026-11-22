# SearchTome v1 results: per-book STAIR training beats BM25 on section retrieval

**The pre-declared primary criterion is met.** On the frozen test split (6,005
queries, six books, 413 leaf sections), a per-book LoRA adapter on `Qwen/Qwen3-1.7B`
that generates the section title scores macro Recall@1 **0.707** against **0.609**
for `bm25_content`: **+0.098 [+0.068, +0.129]**.

It is **not separated from `e5_content`** (0.722; difference −0.015
[−0.055, +0.018]), a dense retriever that needs no training on the book. Reading
the table of contents without training fails (0.203). Questions in train, dev and
test come from the same generator and the same sections, so this measures
in-distribution localization. No IBM affiliation, official STAIR implementation or
verified paper reproduction is claimed.

## What was fixed before scoring

The [protocol](searchtome-v1-protocol.md), its
[phase 2 addendum](searchtome-v1-phase2-addendum.md), the code, the configuration
and the SHA-256 hashes of the six selected adapters were committed in `2c6ddfb`
on 2026-11-16, before any test query was scored. The
test runs used an export of that commit; adapter hashes were checked against the
configuration before the runs started. Each system was scored once. Nothing was
retrained, changed or rerun afterwards.

Unlike earlier experiments in this repository, the freezing commit was made locally
and published together with these results. Its order relative to the test is
recorded by the commit history and the run metadata, not by a hosting timestamp
that precedes the test. On 2026-11-22 the messages of that commit and of the two
that followed were amended, which changed their ids and nothing else: files,
author and dates are identical. The freezing commit was first published as
`d5b64df`.

The per-question rows of every test and development run, the training logs and a
hash manifest are in the [artifacts](benchmarks/searchtome-v1/README.md);
`python scripts/verify_searchtome_v1.py` recomputes the numbers below from them.

The selected system was chosen on development only: `stair_lora_generate` with
`Qwen/Qwen3-1.7B` and adapter `a3` (rank 32, alpha 64, learning rate 2e-4, up to 10
epochs, checkpoint chosen by exact-match accuracy on held-out training queries).
`a3` departs from the released STAIR recipe, which selects on validation loss; the
development log in the addendum records why.

## Test results

Macro averages over the six books; micro is over the 6,005 queries. Differences are
macro Recall@1 minus `bm25_content`, paired bootstrap with 5,000 replicates, seed
42, gold sections resampled within each book.

| System | Recall@1 | Recall@3 | nDCG@3 | MRR@10 | Recall@1 micro | Recall@1 minus `bm25_content` [95%] |
|---|---:|---:|---:|---:|---:|---:|
| e5_content | 0.722 | 0.895 | 0.825 | 0.816 | 0.726 | +0.112 [+0.092, +0.140] |
| stair_lora_constrained, Qwen3-1.7B, `a3` | 0.711 | 0.861 | 0.799 | 0.794 | 0.711 | +0.101 [+0.071, +0.132] |
| **stair_lora_generate, Qwen3-1.7B, `a3`** (primary) | **0.707** | n/a | n/a | n/a | 0.708 | **+0.098 [+0.068, +0.129]** |
| bm25_content | 0.609 | 0.810 | 0.727 | 0.722 | 0.610 | reference |
| arborvault_auto | 0.218 | 0.320 | 0.278 | 0.352 | 0.195 | −0.391 [−0.431, −0.353] |
| stair_constrained, Qwen3-1.7B (zero-shot) | 0.203 | 0.360 | 0.293 | 0.320 | 0.202 | −0.406 [−0.445, −0.355] |
| bm25_title | 0.199 | 0.353 | 0.288 | 0.300 | 0.197 | −0.410 [−0.446, −0.368] |
| arborvault_navigation | 0.182 | 0.265 | 0.231 | 0.222 | 0.140 | −0.427 [−0.466, −0.388] |

The generative system returns one section, so its metrics beyond rank 1 are not
comparable (n/a). The constrained variant ranks every leaf with the same adapters
and is the source for Recall@3 and the ranking metrics.

### Against `e5_content`

| System | Recall@1 difference [95%] | Recall@3 difference [95%] |
|---|---:|---:|
| stair_lora_generate, `a3` | −0.015 [−0.055, +0.018] | not comparable |
| stair_lora_constrained, `a3` | −0.011 [−0.052, +0.021] | −0.034 [−0.060, −0.012] |

At rank 1 the intervals include zero. At rank 3 `e5_content` is ahead with an
interval excluding zero. Against `bm25_content` the constrained variant is ahead at
rank 3: +0.051 [+0.026, +0.075].

### Per book (Recall@1)

| Book | Queries | bm25_content | e5_content | stair_lora_generate `a3` | stair_lora_constrained `a3` | zero-shot |
|---|---:|---:|---:|---:|---:|---:|
| education | 437 | 0.526 | 0.700 | 0.714 | 0.721 | 0.158 |
| finance | 1,214 | 0.495 | 0.594 | 0.675 | 0.683 | 0.152 |
| law | 820 | 0.770 | 0.852 | 0.717 | 0.722 | 0.202 |
| medicine | 1,996 | 0.658 | 0.810 | 0.761 | 0.760 | 0.230 |
| natural_sciences | 579 | 0.710 | 0.796 | 0.798 | 0.794 | 0.313 |
| social_sciences | 959 | 0.496 | 0.577 | 0.578 | 0.583 | 0.161 |

The primary system is above `bm25_content` on five books and **below it on law**
(0.717 against 0.770), as on development. Per-book intervals were not pre-declared
and are not reported.

### Output validity

Of 6,005 generated answers, 4 named no section of the book (0.07%): two were titles
that do not exist in the table of contents, two were a valid title without the list
brackets and count as unparsed. STAIR's strict exact-match scoring gives 0.7068
against 0.7070 with the normalized matching used in the table.

## Readings fixed in the protocol

1. **Zero-shot reading of the table of contents does not work here.** The best
   zero-shot variant selected on development scores 0.203, 0.406 below
   `bm25_content` with an interval excluding zero.
2. **ArborVault as it stands does not solve this task.** `arborvault_auto` is 39
   points below `bm25_content`, far outside the 5-point band; by the protocol's
   rule the engine, not only the selector, needs work.
3. **Titles alone carry little.** `bm25_title` 0.199 against `bm25_content` 0.609.
4. **Per-book STAIR training beats BM25** (addendum, primary criterion): met.

Leave-one-book-out training was an optional diagnostic and was not run. How much of
the gain is memorization of one book, and whether a generic selector that never
sees the target book would work, remain unmeasured.

## Development and test

| System | Development (1,056) | Test (6,005) |
|---|---:|---:|
| e5_content | 0.718 | 0.722 |
| stair_lora_generate, Qwen3-1.7B, `a3` | 0.694 | 0.707 |
| bm25_content | 0.627 | 0.609 |

The selected system was the best of six generative development runs; its test score
is not lower than its development score.

The development run of the secondary system finished after the freeze, as the
addendum states, and played no role in any decision: `stair_lora_constrained` with
`a3` scores Recall@1 0.694 and Recall@3 0.866 on development; against
`bm25_content` +0.067 [+0.023, +0.112] at rank 1 and +0.046 [+0.012, +0.080] at
rank 3; against `e5_content` −0.024 [−0.082, +0.029] at rank 1 and −0.031
[−0.065, +0.000] at rank 3.

## What the method costs

- **Training.** Six adapters in 25 minutes in total on one RTX 4090 (82 to 446
  seconds per book), peak GPU memory 12.2 GB. Each adapter has 34.9 million
  trainable parameters and is a 139.5 MB file, tied to one book and to the exact
  wording of its table of contents.
- **Inference.** The test took 4,404 seconds for 6,005 queries (generative) and
  5,424 seconds (constrained) on the RTX 4090, with the three model runs sharing the
  GPU, so these are upper bounds and not clean latency measurements.
  `bm25_content` took 1.2 seconds and `e5_content` 56 seconds on a laptop GPU.

## Interpretation

These are readings of the numbers above, not additional results.

- The adapters learned the association between question wording and section from
  synthetic questions about the same sections. A model of 1.7 billion parameters is
  enough for that; the 0.5-billion model with the same recipe stayed level with
  BM25 on development.
- Against a content retriever that costs nothing to adapt, the trained selector is
  level at rank 1 and behind at rank 3. On this benchmark the training step buys an
  advantage over lexical search, not over dense retrieval.
- Law is the book where `bm25_content` is strongest (0.770), which suggests high
  lexical overlap between questions and section text; the trained selector reads
  only titles at query time and does not recover that signal.

## Limits

- Train, dev and test questions come from the same generator and the same
  sections; 98 to 100% of development queries target a section that also has
  training queries. No human-written question was scored. A human-written set is
  required before any claim about real use.
- Six books, against 18 in the paper. One seed, one training run per book.
- The selection rule of `a3` and the shared-prefix training loop are declared
  deviations from the released code.
- The task is locating a section inside a known book. It is not corpus-wide search,
  answer generation or abstention.
- No ArborVault default changes. A per-book adapter would be a derived, rebuildable
  index tied to one document version; the store remains the source of truth.

## Cost

One RTX 4090 pod at $0.89 per hour ran for 4 hours 2 minutes, from 09:48 to 13:50
UTC on 2026-11-16, covering the phase-2 steps run on rented hardware (adapter
training, the abandoned question generation, development scoring) and the test,
and was terminated when the results had been copied and their checksums verified. That is at most **$3.58**, within the approved $5; the
provider's billing record was still incomplete when this was written. Cumulative
estimate for the project: about **$11.53**.
