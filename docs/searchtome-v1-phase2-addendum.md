# SearchTome v1, phase 2 addendum: per-book STAIR training

**Status: FROZEN on 2026-11-16.** Written after the phase-1 development runs and
before any training, extended with the development log below, and frozen together
with the [protocol](searchtome-v1-protocol.md) by the commit that precedes any test
scoring. No test query had been scored when it was committed.
No IBM affiliation, official STAIR implementation or verified paper reproduction is
claimed.

## Why phase 2

Phase-1 **development** results (1,056 queries, macro over the six books; chance is
about 0.034). These are development numbers, not evidence of generalization.

| System | Recall@1 | Recall@3 | Recall@1 minus `bm25_content` [95%] |
|---|---:|---:|---:|
| e5_content | 0.718 | 0.896 | +0.091 [+0.052, +0.134] |
| bm25_content | 0.627 | 0.820 | reference |
| stair_constrained, Qwen3-1.7B | 0.228 | 0.387 | −0.400 [−0.457, −0.331] |
| arborvault_auto | 0.218 | 0.300 | −0.410 [−0.459, −0.362] |
| bm25_title | 0.181 | 0.334 | −0.446 [−0.495, −0.391] |
| arborvault_navigation | 0.180 | 0.247 | −0.447 [−0.496, −0.399] |
| stair_generate, Qwen3-1.7B | 0.161 | 0.244 | −0.467 [−0.516, −0.412] |
| stair_constrained, Qwen2.5-0.5B | 0.113 | 0.265 | −0.514 [−0.566, −0.455] |
| stair_generate, Qwen2.5-0.5B | 0.061 | 0.088 | −0.566 [−0.614, −0.511] |

Reading a table of contents zero-shot does not approach content retrieval with
these models, and titles alone carry little (`bm25_title` 0.181 against
`bm25_content` 0.627). What phase 1 ran is STAIR's prompt **without its training
step**: the released method fine-tunes one adapter per book on synthetic questions,
which is how section content reaches the model.

**Decision.** The goal of this line of work is to implement STAIR's method and
establish whether it beats `bm25_content` on this benchmark. Per-book training is
therefore the primary phase-2 system. Leave-one-book-out training, and the three
rules the protocol attached to it, remain as an optional diagnostic.

## Training recipe: adapter `a0`

One LoRA adapter per book, trained only on that book's `train` split, with the
settings of the released code (`stair-clean` `configs/base.yaml` and its argument
builder), pinned in [the configuration](../configs/searchtome-v1.json):

- base model `Qwen/Qwen2.5-0.5B-Instruct` at the pinned revision, bfloat16;
- LoRA rank 16, alpha 32, dropout 0.1 on the attention and MLP projections;
- AdamW, learning rate 1e-4, weight decay 0.05, betas (0.9, 0.95), eps 1e-10,
  gradient clipping 1.0, constant schedule after 20 warm-up steps, 3 epochs,
  16 examples per optimizer step, seed 42;
- STAIR's prompt; target `\n["<leaf title>"]` followed by the EOS token; prompt and
  target tokenized jointly, loss only on tokens after the prompt length;
- validation loss every 30 steps, early stopping after 5 evaluations without
  improvement, best checkpoint kept.

Declared deviations from the released trainer:

1. The loop is implemented in this repository instead of TRL. All examples of a
   book share the system prompt and the table of contents, so each optimizer step
   runs that shared prefix once and the query-plus-answer suffixes in small
   batches. Gradients are accumulated over 16 examples (instead of 4 × 4) and the
   loss is averaged per example. This is the full-sequence gradient, checked
   numerically, and it fits an 8 GB GPU without gradient checkpointing. One
   difference remains: within a step, LoRA dropout on the prefix tokens is sampled
   once instead of once per example.
2. The released pipeline splits its own data 80/10/10. SearchTome ships
   train/dev/test, so validation is **10% of the train split of each book**
   (seed 42). Dev and test never enter training or early stopping.
3. Validation also runs at the final step, so the steps after the last 30-step
   interval are not discarded on small books.

## Systems

- **stair_lora_generate**: STAIR's evaluation path. Greedy decoding, 128 new
  tokens, list parsing as in phase 1 (normalized title or unique section number;
  STAIR's strict exact match and the hallucination rate are also reported).
- **stair_lora_constrained**: every leaf ranked by the log-probability of its
  training-format completion, EOS included. It gives a full ranking; the generative
  system is trained to emit one title, so its Recall@3 is close to its Recall@1.

## Pre-declared criteria

- **Primary.** Macro Recall@1. STAIR beats BM25 if the system selected on
  development beats `bm25_content` **on test** with a paired bootstrap interval
  excluding zero (5,000 replicates, seed 42, gold sections resampled within book).
- **Development gate.** The protocol is frozen and the test scored only if the same
  comparison on development has an interval excluding zero.
- **Secondary.** The same comparison against `e5_content`; Recall@3, nDCG@3 and
  MRR@10; per-book values; hallucination rate and unparsed outputs.
- **What development may choose.** The decoding variant, one adapter among those
  declared in the configuration before training, and one declared base model.

## Escalation if `a0` fails the development gate

One change at a time, in this order. Each new adapter is added to the configuration
before it is trained; at most four further adapter configurations.

1. Training budget: more epochs for the small books, learning rate 2e-4, rank 32.
2. More synthetic questions for sections with few training queries, generated from
   section content with STAIR's question-generation prompt and without any access
   to dev or test queries.
3. A larger base model: `Qwen/Qwen3-1.7B` locally, larger models on rented GPUs
   only after explicit budget approval.
4. Reciprocal-rank fusion with `bm25_content`, reported as a hybrid and not as
   STAIR.

## Development log

Development numbers only (1,056 queries, macro over the six books). No test query
has been scored.

### `a0`, 2026-11-16: fails the development gate

| System | Recall@1 | Recall@3 | Recall@1 minus `bm25_content` [95%] |
|---|---:|---:|---:|
| e5_content | 0.718 | 0.896 | +0.091 [+0.052, +0.134] |
| bm25_content | 0.627 | 0.820 | reference |
| stair_lora_constrained, `a0` | 0.503 | 0.750 | −0.124 [−0.182, −0.069] |
| stair_lora_generate, `a0` | 0.499 | 0.499 | −0.129 [−0.187, −0.074] |

The generative system produced no hallucinated entry and no unparsed output
(strict Recall@1 0.498). Training lifts the same model from 0.061–0.113 zero-shot
to 0.50, and both intervals against `bm25_content` exclude zero on the wrong side.

| Book | generate | constrained | bm25_content | e5_content |
|---|---:|---:|---:|---:|
| education | 0.523 | 0.500 | 0.488 | 0.721 |
| finance | 0.472 | 0.472 | 0.517 | 0.539 |
| law | 0.454 | 0.467 | 0.757 | 0.829 |
| medicine | 0.647 | 0.647 | 0.697 | 0.815 |
| natural_sciences | 0.532 | 0.553 | 0.755 | 0.809 |
| social_sciences | 0.364 | 0.379 | 0.551 | 0.596 |

Diagnostic on training data only (generative Recall@1 of the trained adapter on 100
queries it was trained on, and on the validation queries held out of training):
natural_sciences 0.790 against 0.477 (44 queries); law 0.500 against 0.458 (59
queries). Validation loss was still falling at the last step in three books.
Interpretation, not a result: `a0` has not finished fitting the training queries
(law), and where it fits them better the held-out queries lag (natural_sciences).

**Decision:** escalation step 1. Adapter `a1` was added to the configuration before
it was trained: rank 32, alpha 64, learning rate 2e-4, 10 epochs, everything else as
`a0` (early stopping and best-checkpoint selection on the held-out training
queries stay on).

### `a1` and a larger base model, 2026-11-16: level with BM25, gate not passed

From here on the runs use the rented GPU, and development is scored with the
generative system only (STAIR's evaluation path); the constrained ranking is
reserved for the configuration that is finally selected.

| System (generative) | Recall@1 | Recall@1 minus `bm25_content` [95%] |
|---|---:|---:|
| bm25_content | 0.627 | reference |
| Qwen3-1.7B, `a0` | 0.596 | −0.031 [−0.085, +0.021] |
| Qwen2.5-0.5B, `a1` | 0.593 | −0.035 [−0.076, +0.004] |
| Qwen2.5-0.5B, `a0` | 0.499 | −0.129 [−0.187, −0.074] |

| Book | 0.5B `a0` | 0.5B `a1` | 1.7B `a0` | bm25_content |
|---|---:|---:|---:|---:|
| education | 0.523 | 0.593 | 0.523 | 0.488 |
| finance | 0.472 | 0.417 | 0.522 | 0.517 |
| law | 0.454 | 0.651 | 0.599 | 0.757 |
| medicine | 0.647 | 0.728 | 0.746 | 0.697 |
| natural_sciences | 0.532 | 0.809 | 0.713 | 0.755 |
| social_sciences | 0.364 | 0.359 | 0.475 | 0.551 |

A longer schedule and a larger model each add about nine to ten points. Both
intervals now include zero, so neither configuration is distinguishable from
`bm25_content`, and neither passes the gate. With `a1`, early stopping ended every
book before the tenth epoch. The steps were run side by side rather than strictly in
sequence, to use the rented GPU; each configuration still differs from its reference
by one declared change.

**Decision:** two further runs, both declared in the configuration before training.
`Qwen/Qwen3-1.7B` with `a1` combines the two changes above. Escalation step 2 adds
question set `qa1` (Qwen3-8B, STAIR's question-generation prompt, 200-word chunks,
six questions per chunk, section content only) to the training queries as adapter
`a2`, which is otherwise `a1`.

### `Qwen/Qwen3-1.7B` with `a1`, 2026-11-16: above BM25, gate not passed

| System (generative) | Recall@1 | Recall@1 minus `bm25_content` [95%] |
|---|---:|---:|
| e5_content | 0.718 | +0.091 [+0.052, +0.134] |
| Qwen3-1.7B, `a1` | 0.658 | +0.031 [−0.019, +0.076] |
| bm25_content | 0.627 | reference |

Per book (Recall@1 against `bm25_content`): education 0.686 / 0.488, finance
0.639 / 0.517, law 0.632 / 0.757, medicine 0.806 / 0.697, natural_sciences
0.574 / 0.755, social_sciences 0.611 / 0.551. No hallucinated entry, no unparsed
output. The point estimate is above `bm25_content` for the first time, and the
interval still includes zero.

Training-log finding: on natural_sciences the kept checkpoint is step 30 of 180,
ten steps after warm-up, because validation loss was lowest there (0.151) and then
moved between 0.166 and 0.296. The same book reached 0.713 with `a0` and 0.809 with
the smaller model. Interpretation: token-level loss on 31 to 147 held-out queries is
a noisy selection signal and can rise while answers keep improving.

**Decision:** adapter `a3`, declared before training: `a1` with the checkpoint and
early stopping chosen by exact-match accuracy on the held-out training queries (the
share whose answer greedy decoding reproduces token by token; ties by loss). This
departs from the released recipe, which selects on loss, and it still uses training
data only. `a2` and question set `qa1` stay declared; generating `qa1` failed twice
on GPU memory after the first book, and neither has been trained or scored yet.

### `a3`, 2026-11-16: the development gate is passed

| System (generative) | Recall@1 | Recall@1 minus `bm25_content` [95%] |
|---|---:|---:|
| e5_content | 0.718 | +0.091 [+0.052, +0.134] |
| Qwen3-1.7B, `a3` | 0.694 | +0.066 [+0.023, +0.110] |
| Qwen3-1.7B, `a1` | 0.658 | +0.031 [−0.019, +0.076] |
| bm25_content | 0.627 | reference |
| Qwen2.5-0.5B, `a3` | 0.616 | −0.012 [−0.054, +0.034] |
| Qwen2.5-0.5B, `a1` | 0.593 | −0.035 [−0.076, +0.004] |

| Book | Qwen3-1.7B `a3` | Qwen2.5-0.5B `a3` | bm25_content | e5_content |
|---|---:|---:|---:|---:|
| education | 0.605 | 0.570 | 0.488 | 0.721 |
| finance | 0.622 | 0.606 | 0.517 | 0.539 |
| law | 0.671 | 0.711 | 0.757 | 0.829 |
| medicine | 0.777 | 0.578 | 0.697 | 0.815 |
| natural_sciences | 0.830 | 0.745 | 0.755 | 0.809 |
| social_sciences | 0.657 | 0.485 | 0.551 | 0.596 |

`Qwen/Qwen3-1.7B` with `a3` beats `bm25_content` on development with an interval
excluding zero, and is above it on five of the six books (law is below). Against
`e5_content` the difference is −0.024 [−0.083, +0.028], which does not separate
the two. It produced no hallucinated entry and no unparsed output on 1,056 queries.
Selecting on accuracy raised both models over `a1`.

**Selection for the test:** `stair_lora_generate` with `Qwen/Qwen3-1.7B` and adapter
`a3`. Beyond `a0`, two adapter configurations were trained and scored on
development (`a1` and `a3`, each on two base models) and one was declared and left
untrained (`a2`). The selected number is the best of six generative development
runs, so it is expected to be optimistic. The test, scored once after this protocol is
committed, is the evidence.

## Test plan

Each system is scored once on the 6,005 test queries, with the code and
configuration of the freezing commit and the adapters trained during development
(their SHA-256 hashes are in the configuration; nothing is retrained).

- Phase 1, as in the protocol: `bm25_content`, `bm25_title`, `e5_content`,
  `arborvault_auto`, `arborvault_navigation`, and `stair_constrained` with
  `Qwen/Qwen3-1.7B`.
- Phase 2, primary: `stair_lora_generate` with `Qwen/Qwen3-1.7B` and adapter `a3`.
  **STAIR beats BM25 if its macro Recall@1 exceeds that of `bm25_content` with a
  paired bootstrap interval excluding zero.**
- Phase 2, secondary: the same adapters with `stair_lora_constrained`, for the
  full-ranking metrics; the comparison with `e5_content`; per-book values;
  hallucination rate and unparsed outputs. The development run of this secondary
  system was still in progress at the freeze; its development numbers are reported
  with the results and play no role in any decision.

Whatever the test shows is reported. No configuration is changed, added or rerun
after the first test score.

## Known limits

- Train, dev and test questions come from the same generator and the same
  sections: 98–100% of development queries target a section that also has training
  queries (8 of 1,056 do not). A win measures in-distribution localization, not
  transfer to questions written by people. A human-written set is required before
  any claim about real use.
- Six books, against 18 in the paper; intervals will be wider.
- A per-book adapter stores document-specific associations in weights. In
  ArborVault it would be a derived, rebuildable index tied to one document version;
  the store remains the source of truth.

## Cost

Phase 2 started on the local GPU at **$0**. On 2026-11-16 the project owner approved
up to **$5** of rented GPU time for the escalation steps, recorded in the
configuration. One RTX 4090 pod at $0.89 per hour is used, created with automatic
termination after five hours so that the cap cannot be exceeded. The amount actually
spent is reported with the results.
