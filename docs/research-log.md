# Research log: experiments before the STAIR line

Before returning to STAIR's own task, ArborVault measured three neighbouring problems:
retrieving the right paragraphs inside a known document, abstaining on questions the
document cannot answer, and verifying that a retrieved paragraph supports an answer.
**None of these experiments promoted a model or changed a production default.** They
stay in the repository because their protocols, data and per-query artifacts are
reproducible, and because their negative results are why the project went back to
the task STAIR defines. The current line of work is in the
[SearchTome v1 results](searchtome-v1-results.md).

Entries are newest first. The text of each entry is the summary published with the
experiment; numbers from different entries use different data and tasks and must not
be compared with each other or with SearchTome.

| Experiment | Task | Outcome |
|---|---|---|
| Support v3 | Does a paragraph support the answer? Small reader adapted with LoRA | Not promoted; an entity-order shortcut explains the apparent relation gain |
| Support v2 | The same, with negation, direction and date contrasts | Not promoted; useful negation cases rejected, reversed relations at chance |
| Support v1 | The same, with human hard negatives from SQuAD 2.0 | +5.63 points accuracy over the previous head; abstention remains weak |
| Abstention v3 | Navigation and abstention on 20 new manuals | Primary abstention result is null |
| Navigation v2 | Budgeted tree navigation, three models | Exploratory; no training, no promotion |
| Long manuals v1 | Evidence retrieval in 12 long manuals | No model promoted; dense E5 has the best coverage-first recall |
| Cross-encoder CV v1 | Five-fold cross-validation on 840 QASPER questions | Training gain within noise; no model promoted |
| Candidate scoring v1 | Independent candidate scoring, 120 development questions | Development only; no model replaced |
| Routing v2 | Qwen3 routing fine-tuning on QASPER | Fine-tuning fails the promotion rules; base model retained |

## Support v3: reader adaptation

**Reader adaptation v3 is not promoted.** A small MiniLM LoRA experiment
improves controlled temporal rejection to **318/320**, with no useful temporal
cases lost. However, it rejects **34/320 useful negation cases**. Apparent relation
progress (**204/320** unsupported rejections) collapses to **2/320**, with 6 useful
losses, when equivalent questions change the order of actor names. That extra
stress test was published during training, before any test scoring, after a
static review found a shortcut in the original relation test. On 768 new human
questions, conservative rejection remains weak: **5/384** unsupported versus
**40/384** for v1, with 0 versus 6 useful losses. No production default changes.
Read the [results and failure analysis](support-v3-results.md),
[initial protocol](support-v3-protocol.md),
[explicit pre-test addendum](support-v3-order-addendum.md),
[dataset](../datasets/support-v3/README.md) and
[weights and reproduction guide](benchmarks/support-v3/README.md).

## Support v2: semantic abstention

**Semantic abstention v2 is not promoted.** New negation, direction and
date contrasts improve conservative wrong-year rejection from **22/192 to
126/192**, with no useful temporal cases lost. However, the selected small
nonlinear head rejects **50/192 useful negation cases**, and reversed relations
remain at chance. On **1,024 new human questions**, it rejects **33/512** unsupported
cases versus **48/512** for the previous head, with 6 versus 9 useful rejections.
These are separate human and synthetic tests, not a pooled success score.
The new heads remain research artifacts; no production defaults change.
Read the [results and diagnosis](support-v2-results.md),
[frozen protocol](support-v2-protocol.md),
[dataset](../datasets/support-v2/README.md) and
[reproducible artifacts](benchmarks/support-v2/README.md).

## Support v1: human hard negatives for the support classifier

**Human hard negatives for the support classifier.** On 1,120 held-out
[SQuAD 2.0 questions](../datasets/support-v1/README.md), the retrained acceptance
head reaches **66.96% accuracy**, versus **61.34%** for the previous head and
**62.23%** for raw relevance. The primary gain is **+5.63 points**, paired
article-bootstrap 95% interval **[+2.77, +8.57]**. It mainly preserves more useful
paragraphs: at the balanced setting, false useful rejections fall from 176 to
98, while unsupported cases accepted rise from 257 to 272. At the conservative
setting it rejects only **46/560 unsupported cases**, with **12/560 useful cases
lost**. Abstention remains weak. This tests supplied-paragraph support, not
retrieval recall or generated-answer correctness. Only a 385-coefficient head
was trained, entirely on local CPU; no production default changes. Read the
[full results and errors](support-v1-results.md),
[frozen protocol](support-v1-protocol.md) and
[reproducible artifacts](benchmarks/support-v1/README.md).

## Abstention v3: expanded navigation and abstention validation

**Expanded navigation and abstention validation.** A frozen test on 20
new Python manuals contains 240 answerable and 240 unknown cases, with four
separate new calibration manuals. Historical documents fit and select a small
acceptance probe over a frozen MiniLM cross-encoder. For guided cross-encoder
retrieval, ungated evidence recall is **95.42%**, matching its flat baseline;
Qwen guided reaches **89.58%** and full-leaf E5 **90.83%**. For cross-encoder
retrieval, the conservative raw gate rejects **157/240** unknowns and
**7/240** answerable cases; the joint context probe rejects
**157/240** and **7/240**, respectively. A raw-plus-question-only control
rejects **186/240** unknowns and **27/240** answerable cases.
The new conservative context gate is inactive after calibration: the primary
abstention result is null. The balanced setting shows an uncertain tradeoff.
All tradeoffs, Qwen/E5 controls and uncertainty are in the
[full report](abstention-v3-results.md) and
[frozen protocol](abstention-v3-protocol.md). Annotations are synthetic;
this remains a single-domain study with no production-default change.

## Navigation v2: budgeted navigation and Tacit comparison

**Budgeted navigation and Tacit comparison.** A frozen test on six new
Python manuals compares Qwen3-4B, a pretrained cross-encoder and Tacit-4B with the
same 64/128 candidate-evaluation limits. At 64 pairs, lexical-assisted tree recall
is **0.9375**, **0.9583** and **0.9167**, respectively;
their previous-policy tree controls score **0.4375**, **0.4167** and **0.3750**.
The new policy retains alternatives and limits branch spending; its guided variant
also uses global lexical evidence and is explicitly a hybrid. The test has only
48 answerable and 48 unanswerable synthetic cases, with separate calibration,
so model differences remain exploratory. No new training or production promotion.
Read the [full policy ablations, abstention and costs](navigation-v2-results.md)
and [frozen protocol](navigation-v2-protocol.md).

## Long manuals v1: a new long-manual test

**New long-manual test.** On 12 previously unused ArborVault manuals,
coverage-first Recall@5 is **0.9167** for Qwen base, **0.9250** for the previously
adapted cross-encoder, **0.9417** for its base and **0.9500** for E5. The test has
120 answerable and 168 unanswerable query-document cases; four separate manuals
calibrate abstention. The adapted cross-encoder's conservative gate rejects
130/168 unknown cases and 5/120 answerable cases, with recall **0.8833**.
Documents are longer and more hierarchical, but questions are assistant-authored
synthetic data without independent human adjudication. This is evidence retrieval
inside a known document, not an end-to-end RAG or STAIR reproduction result.
Read the [full results, tree/flat ablation and limitations](long-manuals-v1-results.md)
and [dataset card](../datasets/long-manuals-v1/README.md). No production model is promoted.

## Cross-encoder CV v1: five-fold document cross-validation

**Five-fold document cross-validation.** On 840 previously collected QASPER
questions (700 answerable, 140 unknown), pooled out-of-fold Recall@5 is **0.7144**
for Qwen base, **0.6708** for the adapted cross-encoder, **0.6580** for its base and
**0.5851** for E5. The cross-encoder's training gain is only **+1.29 points**, with
a paired interval including zero. Its conservative maximum-score gate rejects
15/140 unknown questions but also 17/700 answerable questions. No production model
is promoted. Read the [CV results and abstention tradeoffs](cross-encoder-cv-v1-results.md)
and [frozen protocol](cross-encoder-cv-v1-protocol.md). This retrospective CV
explicitly reuses historical train/dev/test questions with new document-separated
folds; it is not a newly untouched test.

## Candidate scoring v1: 120-question development experiment

**120-question development experiment:** independent candidate scoring with BM25 reranking
reaches Recall@5 **0.8000** for Qwen base and **0.7867** for its new LoRA. A small
retrieval-pretrained cross-encoder improves from **0.7217** to **0.8100**; standard-text
E5 vector retrieval reaches **0.7100**. Tree traversal trails matched flat reranking,
and abstention remains unresolved. This is exploratory development on 100 answerable
and 20 unknown questions, with one training seed; no production model was replaced.
Read the [complete candidate-scoring results](candidate-scoring-v1-results.md)
and [frozen protocol](candidate-scoring-v1-protocol.md). These are **development**
scores and must not be compared directly with the historical test figures below.

## Routing v2: QASPER pilot and post-hoc diagnosis

**Historical routing v2 pilot:** on a separate QASPER test, base plus lexical retrieval
reaches Recall@5 **0.7558**, versus **0.7442**
for MiniLM vector retrieval; this small difference does not establish superiority.
Greedy navigation is **0.7058** for the base and **0.4025**
for the selected adapter. With up to four decoding hypotheses, the matched results are
**0.7375** and **0.6983**.
The additional beam-base-plus-lexical ablation reaches **0.8025**,
with uncertainty overlapping the dense baseline; it was not promoted based on this test.
Fine-tuning fails the development promotion rules; retain the base.

See the [complete results, uncertainty and failures](routing-v2-results.md),
[fixed protocol](routing-v2-experiment.md) and [dataset card](../datasets/qasper-routing-v2/README.md).
This pilot retrieves paragraphs inside a known document; it does not measure corpus-wide
search or generated-answer quality. The [historical v1 experiment](evaluation.md#qwen3-4b-qlora-on-runpod)
and its [error audit](qwen3-error-analysis.md) remain available separately.

**Post-hoc diagnosis:** adapted routing already loses recall on correct oracle states.
Read the [base / step-88 / step-175 diagnostics and 50-failure evidence audit](routing-v2-diagnostics.md).
The audit is AI-assisted and leaves the published labels and test scores unchanged.

## Older records

- [Evaluation protocol and history](evaluation.md): metrics, corpus alignment, controls
  and every measured run of the engine up to v0.3.
- [Base model, fine-tuning and reproducible evaluation](llm-evaluation.md), the
  [routing v1 fine-tuning recipe](qwen3-fine-tuning.md) and its
  [error audit](qwen3-error-analysis.md).
- [Routing v2 original proposal](routing-v2-plan.md) and
  [diagnostic protocol](routing-v2-diagnostic-protocol.md).
