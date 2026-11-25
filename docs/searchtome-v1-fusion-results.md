# SearchTome v1 fusion results: a hybrid with STAIR beats retrieval without it

**Both pre-declared criteria are met.** On the frozen test split (6,005 questions,
six books), rank fusion of dense retrieval, the STAIR selector and BM25
(`rrf_e5_stair_bm25`) reaches macro Recall@1 **0.790** against **0.722** for
`e5_content`, the best system without STAIR selected on development: **+0.069
[+0.047, +0.086]**. It is also above the standard hybrid without STAIR,
`rrf_e5_bm25` (0.724): **+0.066 [+0.049, +0.082]**.

This is a hybrid, not STAIR alone: on its own the selector is level with
`e5_content` at rank 1 and behind it at rank 3. The questions are synthetic and
in-distribution, the STAIR component needs one trained adapter per book, and this
is the second use of the same test split. No IBM affiliation, official STAIR implementation or verified paper
reproduction is claimed.

## What was fixed before scoring

The [phase 3 addendum](searchtome-v1-phase3-addendum.md), the configuration and the
code were frozen in commit `9b848b0` and pushed to the public repository before the
test. The host created the CI run triggered by that push at 16:42:31 UTC on
2026-11-22 (run 45045335065). The test started at 16:42:45 UTC and finished 62
seconds later, by the local clock of the machine that ran it. The host therefore
attests the time of the freeze; the start of the test is a local record.

The reference, the candidate and every `k` were chosen on development by the rules
of the addendum. The runner recomputed that selection and the development gate
before it read a test row, and would have refused a plan that differed. The four
selected combinations were scored once. Nothing was changed, added or rerun
afterwards.

The fused rows of both splits, the summaries and a hash manifest are in the
[artifacts](benchmarks/searchtome-v1-fusion/README.md);
`python scripts/verify_searchtome_fusion.py` recomputes the fused rows, the macro
and micro averages, the development gate and the two pre-declared comparisons from
the published phase 2 rows. The other intervals and the per-book values below are
those of `test/summary.json`, which the two commands under Reproduce in the
artifacts guide regenerate.

## Test results

Macro averages over the six books; micro is over the 6,005 questions. Intervals are
95% paired bootstrap intervals, 5,000 replicates, seed 42, gold sections resampled
within each book.

| System | Recall@1 | Recall@3 | nDCG@3 | MRR@10 | Recall@1 micro | Recall@1 minus `e5_content` [95%] |
|---|---:|---:|---:|---:|---:|---:|
| `rrf_e5_stair_bm25`, k = 1 (candidate) | 0.790 | 0.938 | 0.878 | 0.867 | 0.787 | +0.069 [+0.047, +0.086] |
| `rrf_e5_stair`, k = 5 (pair) | 0.757 | 0.923 | 0.855 | 0.844 | 0.759 | +0.035 [+0.009, +0.057] |
| `rrf_stair_bm25`, k = 1 | 0.736 | 0.913 | 0.841 | 0.829 | 0.734 | +0.014 [−0.023, +0.043] |
| `rrf_e5_bm25`, k = 1 (control) | 0.724 | 0.902 | 0.829 | 0.818 | 0.727 | +0.002 [−0.011, +0.013] |
| `e5_content` (reference) | 0.722 | 0.895 | 0.825 | 0.816 | 0.726 | reference |
| `stair_lora_constrained`, `a3` | 0.711 | 0.861 | 0.799 | 0.794 | 0.711 | −0.011 [−0.052, +0.021] |
| `bm25_content` | 0.609 | 0.810 | 0.727 | 0.722 | 0.610 | −0.112 [−0.140, −0.092] |

The three single systems are the published phase 2 components. The four `rrf_`
systems are reciprocal rank fusions of their ten best leaves per question, with no
model.

## The pre-declared criteria

- **Primary: met.** Candidate minus reference in macro Recall@1 is +0.069
  [+0.047, +0.086]. A hybrid with STAIR is better than `e5_content`.
- **Secondary, control: met.** Candidate minus `rrf_e5_bm25` is +0.066
  [+0.049, +0.082]. It is also better than the standard hybrid without STAIR.

Both hold, so the answer to the question of the addendum is yes on this benchmark:
combining the STAIR selector with content retrieval is better than the best
retrieval that does not use STAIR, a BM25 plus dense hybrid included.

## Other comparisons

Descriptive, as declared. An interval that includes zero is reported as not shown.

Every selected combination against the two single baselines, the control and the
pair, in macro Recall@1; each cell is row minus column with its 95% interval. The
first row holds the primary comparison (against `e5_content`) and the control
comparison (against `rrf_e5_bm25`).

| | `e5_content` | `bm25_content` | `rrf_e5_bm25` (control) | `rrf_e5_stair` (pair) |
|---|---:|---:|---:|---:|
| `rrf_e5_stair_bm25`, k = 1 | +0.069 [+0.047, +0.086] | +0.181 [+0.165, +0.200] | +0.066 [+0.049, +0.082] | +0.034 [+0.022, +0.045] |
| `rrf_e5_stair`, k = 5 | +0.035 [+0.009, +0.057] | +0.148 [+0.126, +0.173] | +0.033 [+0.010, +0.055] | n/a |
| `rrf_stair_bm25`, k = 1 | +0.014 [−0.023, +0.043] | +0.126 [+0.102, +0.149] | +0.012 [−0.019, +0.038] | −0.021 [−0.039, −0.008] |
| `rrf_e5_bm25`, k = 1 | +0.002 [−0.011, +0.013] | +0.115 [+0.099, +0.135] | n/a | −0.033 [−0.055, −0.010] |

The same in macro Recall@3:

| | `e5_content` | `bm25_content` | `rrf_e5_bm25` (control) | `rrf_e5_stair` (pair) |
|---|---:|---:|---:|---:|
| `rrf_e5_stair_bm25`, k = 1 | +0.043 [+0.033, +0.052] | +0.128 [+0.114, +0.143] | +0.036 [+0.027, +0.044] | +0.014 [+0.008, +0.021] |
| `rrf_e5_stair`, k = 5 | +0.029 [+0.016, +0.039] | +0.113 [+0.097, +0.131] | +0.021 [+0.009, +0.032] | n/a |
| `rrf_stair_bm25`, k = 1 | +0.018 [+0.002, +0.031] | +0.103 [+0.087, +0.119] | +0.011 [−0.003, +0.023] | −0.010 [−0.019, −0.003] |
| `rrf_e5_bm25`, k = 1 | +0.007 [+0.0004, +0.014] | +0.092 [+0.081, +0.106] | n/a | −0.021 [−0.032, −0.009] |

- The pair of `e5_content` and STAIR is above `e5_content` and above the control
  without `bm25_content`.
- Inside the candidate, `bm25_content` adds to the pair at rank 1 and at rank 3
  (the candidate at k = 1 against the pair at k = 5, each at its selected `k`).
  Added to `e5_content` alone it is not shown to help at rank 1; at rank 3 its
  interval is above zero only by a lower bound of +0.0004.
- STAIR fused with `bm25_content` alone is not shown to beat `e5_content` or the
  control at rank 1, and it is below the pair.

### Per book (Recall@1)

| Book | Questions | `bm25_content` | `e5_content` | `stair_lora_constrained` | `rrf_e5_bm25` | `rrf_stair_bm25` | `rrf_e5_stair` | `rrf_e5_stair_bm25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| education | 437 | 0.526 | 0.700 | 0.721 | 0.689 | 0.719 | 0.762 | 0.773 |
| finance | 1,214 | 0.495 | 0.594 | 0.683 | 0.604 | 0.689 | 0.685 | 0.712 |
| law | 820 | 0.770 | 0.852 | 0.722 | 0.855 | 0.789 | 0.807 | 0.880 |
| medicine | 1,996 | 0.658 | 0.810 | 0.760 | 0.797 | 0.771 | 0.825 | 0.827 |
| natural_sciences | 579 | 0.710 | 0.796 | 0.794 | 0.798 | 0.822 | 0.838 | 0.876 |
| social_sciences | 959 | 0.496 | 0.577 | 0.583 | 0.602 | 0.624 | 0.623 | 0.673 |

On each of the six books the candidate is above `e5_content`, above every single
component and above the control. These are point values: per-book intervals were
not pre-declared and are not reported.

### Deeper in the list

For the candidate, the gold section is among the first three leaves for 0.938 of
the questions, among the first five for 0.969 and among the first ten for 0.987
(macro). For `e5_content` the last two values are 0.940 and 0.973. Recall@5 and
Recall@10 were not among the declared descriptive metrics; the frozen runner
computes them for every system and they are in the summaries.

## Development and test

| System | Development (1,056) | Test (6,005) |
|---|---:|---:|
| `rrf_e5_stair_bm25`, k = 1 | 0.774 | 0.790 |
| `rrf_e5_stair`, k = 5 | 0.752 | 0.757 |
| `rrf_stair_bm25`, k = 1 | 0.724 | 0.736 |
| `rrf_e5_bm25`, k = 1 | 0.716 | 0.724 |
| `e5_content` | 0.718 | 0.722 |

The addendum expected the selected development value to be optimistic, because the
gate was passed only at the selected `k`. On test none of the five systems is lower
than on development, and the candidate's difference from the reference is +0.069
against +0.056 on development.

## Interpretation

These are readings of the numbers above, not additional results.

- The value of the STAIR selector on this benchmark is as a second signal. Alone it
  is level with dense retrieval at rank 1 and behind it at rank 3; fused with it and
  BM25, the result is seven points higher at rank 1, while fusing dense retrieval
  with BM25 alone is not shown to help at rank 1. A selector that reads titles and a
  retriever that reads content make different mistakes.
- The gold section is almost always in the fused first ten and first for 0.790 of
  the questions (macro). What remains is mostly an ordering problem, which a second stage
  that reads the candidate sections could address. That has not been tried.
- The fusion itself costs nothing: it uses ranks that already exist. The hybrid
  still costs what its parts cost, and the STAIR part needs a trained adapter per
  book and a language-model pass per question.

## Limits

- Train, dev and test questions come from the same generator and the same
  sections. No question written by a person has been scored.
- Six books, one training seed for the STAIR component.
- The test split has now been used twice: once for the eight phase 2 systems and
  once for these four. Further tuning measured on this split would not be credible;
  the next improvement needs new data.
- The selected `k` is the edge of a four-value grid. The test confirms the selected
  setting; the other values of `k` were not scored on test.
- The intervals are driven by the smallest book: education has eight leaves, so
  eight resampling units carry one sixth of the macro average. A percentile
  bootstrap over eight units is approximate.
- The dense component is `E5-base-v2`. Whether STAIR adds to a stronger dense
  retriever is not known.
- Only ranks over the first ten leaves are fused. Score-based fusion and learned
  weights were out of scope.
- The task is locating a section inside a known book. No ArborVault default
  changes.

## Cost

Local CPU only, **$0**. Cumulative estimate for the project unchanged at about
**$11.53**.
