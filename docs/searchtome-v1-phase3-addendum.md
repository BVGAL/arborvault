# SearchTome v1, phase 3 addendum: does STAIR add to content retrieval?

**Status: FROZEN on 2026-11-22.** The method, the selection rules and the first
version of the criteria were written after the
[phase 2 results](searchtome-v1-results.md) and before any fused score was computed
on either split. The development log was added afterwards, a review before the
freeze changed the plan as that log records, and the plan is frozen by the commit
that precedes any fused test scoring. No fused test score had been computed when it
was committed. The
[protocol](searchtome-v1-protocol.md) and the
[phase 2 addendum](searchtome-v1-phase2-addendum.md) are unchanged.
No IBM affiliation, official STAIR implementation or verified paper reproduction is
claimed.

## Question

Phase 2 showed that a per-book STAIR selector beats `bm25_content` and is level with
`e5_content` at rank 1. A selector that reads titles and a retriever that reads
content may make different mistakes. The question is whether combining them is
better than the best retrieval that does not use STAIR, a standard BM25 plus dense
hybrid included.

A hybrid is reported as a hybrid, never as STAIR.

## What is known when this is written

The test scores of the three components are public, in aggregate and per question.
A fused ranking is a deterministic function of those published rows, so the fused
test scores could be computed by anyone. They have not been computed here, the
runner refuses the test split until this plan is frozen, and every choice below is
made on development by a mechanical rule.

## Method

Reciprocal rank fusion, with no model and no GPU: for each question, a leaf scores
the sum over the fused components of `1 / (k + rank)`, with `rank` starting at 1.

- **Input.** The ten highest-ranked leaves that each component published per
  question in the [phase 2 artifacts](benchmarks/searchtome-v1/README.md), verified
  against their manifest. A leaf absent from a list adds nothing. Component rows
  are paired by question id.
- **Components.** `e5_content`, `stair_lora_constrained` with `Qwen/Qwen3-1.7B` and
  adapter `a3` (the ranking variant of the phase 2 primary system), `bm25_content`.
- **Weights.** Equal.
- **Ties.** With equal weights two components that swap their first two leaves tie
  exactly. The leaf placed higher by the first-listed component wins, then the next
  component, then the lower leaf index. A component places a leaf it did not list
  below every leaf it listed, and decides nothing between two leaves it did not
  list. Components are listed by their development Recall@1, fixed before any
  fused score: e5 0.718, stair 0.694, bm25 0.627.
- **Arithmetic.** Exact fractions, so that ties do not depend on rounding.
- **Output.** The ten highest fused leaves.

| Combination | Components, in tie-break order | Role |
|---|---|---|
| `rrf_e5_bm25` | e5, bm25 | Control: the standard hybrid without STAIR |
| `rrf_stair_bm25` | stair, bm25 | The step left open in the phase 2 escalation |
| `rrf_e5_stair` | e5, stair | Pair: STAIR added to dense retrieval |
| `rrf_e5_stair_bm25` | e5, stair, bm25 | STAIR added to the standard hybrid |

`k` is one of 1, 5, 20, 60 (60 is the usual default). Nothing else is tuned: no
weights, no other fusion rule, no other component.

## Selection on development

1. For each combination, the `k` with the highest development macro Recall@1; ties
   go to the larger `k`.
2. **Reference**: the system without STAIR with the highest development macro
   Recall@1 among `e5_content`, `bm25_content` and `rrf_e5_bm25` at its selected `k`.
3. **Candidate**: the combination with STAIR with the highest development macro
   Recall@1 at its selected `k`.

The same grid and the same rule apply to both sides. The side with STAIR
additionally chooses among three combinations, twelve settings against six.

## Pre-declared criteria

All intervals are the 95% paired bootstrap intervals of the protocol (5,000
replicates, seed 42, gold sections resampled within book). An interval is above
zero when its unrounded lower bound is strictly greater than zero.

- **Development gate.** The fused test is scored only if candidate minus reference
  in macro Recall@1 on development has an interval above zero. If the gate fails,
  the result is reported as development only.
- **Primary.** A hybrid with STAIR is better than the reference if candidate minus
  reference in macro Recall@1 **on test** has an interval above zero.
- **Secondary, control.** It is also better than the standard hybrid without STAIR
  if candidate minus `rrf_e5_bm25`, at its selected `k`, in macro Recall@1 on test
  has an interval above zero. The answer to the question above is yes only if both
  this and the primary hold.
- **Secondary, descriptive.** Every selected combination against `e5_content`,
  `bm25_content`, the control and the pair; Recall@3, nDCG@3 and MRR@10; per-book
  values.
- **Reading.** An interval that includes zero is reported as not shown. Whatever
  the test shows is reported. Nothing is changed, added or rerun after the first
  fused test score.

The four combinations are scored once on test, each at its selected `k`. The runner
refuses to score unless the plan in the configuration equals what these rules
select on development and the gate is passed.

## Development log

### 2026-11-22: the grid, the selection and the gate

The method, the selection rules and the first version of the criteria were written
before these numbers existed; the review recorded below amended the criteria
(changes 1 and 2) and spelled out the method (changes 3 and 4). All values are
**development** (1,056 questions, macro over the six books). The summary and the
fused rows of the selected settings are in
[`benchmarks/searchtome-v1-fusion/dev/`](benchmarks/searchtome-v1-fusion/dev/).

Recall@1 on the declared grid; the selected `k` is in bold.

| Combination | k = 1 | k = 5 | k = 20 | k = 60 |
|---|---:|---:|---:|---:|
| `rrf_e5_bm25` | **0.716** | 0.710 | 0.709 | 0.709 |
| `rrf_stair_bm25` | **0.724** | 0.703 | 0.700 | 0.699 |
| `rrf_e5_stair` | 0.751 | **0.752** | 0.750 | 0.749 |
| `rrf_e5_stair_bm25` | **0.774** | 0.757 | 0.752 | 0.752 |

Single systems and each combination at its selected `k`:

| System | Recall@1 | Recall@3 | MRR@10 | Recall@1 minus `e5_content` [95%] |
|---|---:|---:|---:|---:|
| `rrf_e5_stair_bm25`, k = 1 | 0.774 | 0.948 | 0.863 | +0.056 [+0.012, +0.094] |
| `rrf_e5_stair`, k = 5 | 0.752 | 0.929 | 0.845 | +0.034 [−0.003, +0.067] |
| `rrf_stair_bm25`, k = 1 | 0.724 | 0.919 | 0.827 | +0.005 [−0.044, +0.048] |
| `e5_content` | 0.718 | 0.896 | 0.809 | reference |
| `rrf_e5_bm25`, k = 1 | 0.716 | 0.900 | 0.815 | −0.002 [−0.029, +0.022] |
| `stair_lora_constrained`, `a3` | 0.694 | 0.866 | 0.786 | −0.024 [−0.082, +0.029] |
| `bm25_content` | 0.627 | 0.820 | 0.737 | −0.091 [−0.134, −0.052] |

By the declared rules:

- **Reference: `e5_content`.** The standard hybrid without STAIR does not exceed it
  at any `k`; the margin at its best `k` is 0.002, well inside the noise.
- **Candidate: `rrf_e5_stair_bm25` with k = 1.**
- **The development gate is passed**: candidate minus reference in macro Recall@1
  is +0.056 [+0.012, +0.094].

The candidate against each baseline, for information:

| Candidate minus | Recall@1 [95%] | Recall@3 [95%] |
|---|---:|---:|
| `e5_content` (reference) | +0.056 [+0.012, +0.094] | +0.051 [+0.035, +0.067] |
| `rrf_e5_bm25`, k = 1 (control) | +0.058 [+0.025, +0.087] | +0.048 [+0.029, +0.068] |
| `rrf_e5_stair`, k = 5 (pair) | +0.022 [−0.000, +0.044] | +0.019 [+0.003, +0.036] |
| `bm25_content` | +0.147 [+0.115, +0.177] | +0.128 [+0.103, +0.155] |

| Book | `bm25_content` | `e5_content` | `stair_lora_constrained` | `rrf_e5_bm25` | `rrf_e5_stair` | `rrf_e5_stair_bm25` |
|---|---:|---:|---:|---:|---:|---:|
| education | 0.488 | 0.721 | 0.605 | 0.663 | 0.721 | 0.686 |
| finance | 0.517 | 0.539 | 0.622 | 0.550 | 0.600 | 0.656 |
| law | 0.757 | 0.829 | 0.658 | 0.868 | 0.836 | 0.862 |
| medicine | 0.697 | 0.815 | 0.780 | 0.815 | 0.838 | 0.850 |
| natural_sciences | 0.755 | 0.809 | 0.830 | 0.798 | 0.840 | 0.883 |
| social_sciences | 0.551 | 0.596 | 0.672 | 0.601 | 0.677 | 0.707 |

The candidate is above `e5_content` on five books and below it on education, the
smallest (86 development questions).

**How fragile the gate is.** For the candidate combination it is passed only at the
selected `k`, which is the edge of the grid and the best of four values:

| Combination | k = 1 | k = 5 | k = 20 | k = 60 |
|---|---:|---:|---:|---:|
| `rrf_e5_stair_bm25` minus `e5_content` | +0.056 [+0.012, +0.094] | +0.039 [−0.004, +0.077] | +0.034 [−0.011, +0.074] | +0.034 [−0.011, +0.074] |
| `rrf_e5_stair` minus `e5_content` | +0.032 [+0.0001, +0.062] | +0.034 [−0.003, +0.067] | +0.032 [−0.004, +0.064] | +0.031 [−0.005, +0.063] |

Every setting that fuses STAIR with `e5_content` is three to six points above
`e5_content`. Under the declared rule two of the eight have an interval above zero:
the candidate, and `rrf_e5_stair` at k = 1, whose lower bound of +0.0001 would
change sign with another bootstrap seed. Only the candidate is clear of zero. The
selected 0.774 is expected to be optimistic. The grid is not extended and nothing
is re-selected.

**Where the gain comes from.** `e5_content` and the STAIR component name the same
leaf first on 665 of the 1,056 questions, and are right on 603 of those. On the 391
where they disagree, `e5_content` is right on 158, STAIR on 142 and neither on 91.
Interpretation: the two make different mistakes, which is what fusion can use;
adding `bm25_content` to `e5_content` alone gives nothing, so the gain is not a
generic effect of adding a second ranker. Adding `bm25_content` to the pair raises
the point estimate mainly at k = 1: triple minus pair at the same `k` is +0.023
[−0.002, +0.047] there and +0.002 to +0.005 at larger `k`, every interval
including zero. The triple is the candidate by the declared rule; it is not
established as better than the pair.

### 2026-11-22: review before the freeze

The plan, the code and the development log were reviewed before the freeze by
independent reviewers restricted to development data, and the fusion was
reimplemented from the text of this document alone. That reimplementation
reproduced every development value, all 16 grid cells and every position of the
four fused files. The review led to these changes, all made before any fused test
score existed:

1. **The control is scored on test.** The question names the standard hybrid, and
   the reference was chosen over it by 0.002. The comparison of the candidate with
   `rrf_e5_bm25` is now a declared secondary criterion, and all four selected
   combinations are scored once instead of the candidate alone.
2. **The criteria name the metric, the level and the direction**, and say how an
   interval that includes zero is read.
3. **The tie rule for a leaf a component did not list is written out.** The code
   already behaved this way; the text did not say it.
4. **Component rows are paired by question id** instead of by position, so the
   order of the published test files cannot stop the single test run.
5. **The runner checks the frozen plan against the development selection and the
   gate** before it reads a test row, computes everything before it writes a file,
   and records the two verdicts.
6. **A false sentence was corrected**: the log said only one setting had an
   interval excluding zero; under the declared rule there are two.
7. **Limits were added** below.
8. **Three sentences were reworded.** In the selection section, the statement that
   the comparison favours neither side became the count of twelve settings against
   six. In the log, the sentence on `bm25_content` now gives the triple-minus-pair
   intervals. The opening sentence of the first log entry was narrowed from
   "everything above" to the method, the selection rules and the first version of
   the criteria.

A second check of the revised plan ran the unmodified test command on development
rows standing in for the test split, with the plan exactly as frozen here, and
added unit tests for that command.

None of these changes alters a development number: the fused development rows are
byte-identical before and after. During the review one file-name search scanned
the already published phase 2 test summary and metadata files without returning
their content; no test row was read and no fused test score was computed.

## Test plan

Scored once on the 6,005 test questions, with the code and configuration of the
freezing commit, from the published phase 2 test rows:

| System | k | Role |
|---|---:|---|
| `rrf_e5_stair_bm25` | 1 | Candidate |
| `e5_content` | n/a | Reference (published component) |
| `rrf_e5_bm25` | 1 | Control |
| `rrf_e5_stair` | 5 | Pair |
| `rrf_stair_bm25` | 1 | Descriptive |

## Known limits

- All limits of phase 2 remain: synthetic questions from the same generator and
  sections for train, dev and test; six books; one training seed.
- The STAIR component was itself selected on development (adapter, checkpoint rule,
  base model), while `e5_content` and `bm25_content` were not tuned on it. Fused
  development scores that include STAIR are therefore expected to be optimistic;
  the test is the evidence.
- The selected `k` is the edge of a four-value grid. The development gate is not
  corrected for the choice among three combinations and four values of `k`.
- The intervals are driven by the smallest book. Education has eight leaves, so
  eight resampling units carry one sixth of the macro average and about 60% of the
  bootstrap variance of the development difference. A percentile bootstrap over
  eight units is approximate, on development and on test.
- The test split has already been used once for each of the eight phase 2 systems.
  The fused systems are new systems scored once, selected without test access, but
  this is a second use of the same split.
- That the rules were written before the development numbers is stated by the
  author: the plan and its development log are committed together.
- Only ranks are fused. The published rows hold the first ten leaves and no
  per-leaf scores (the STAIR rows carry only the log-probability of their first
  leaf), so score-based fusion and deeper lists are out of scope.
- A positive result would describe a hybrid that still needs one trained adapter
  per book.

## Cost

Local CPU only, **$0**.
