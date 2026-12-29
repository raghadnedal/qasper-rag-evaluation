# Phase 5 supplement · Exploratory post hoc Dense + reranking

Dense + reranking improved test Recall@5 by 5.05 percentage points over Dense.
Its 1.41-point Recall@20 advantage over Hybrid + reranking translated into only
a 0.08-point observed Recall@5 advantage (95% interval −1.06 to +1.20).
Neither split establishes a clear early-retrieval advantage over reranked Hybrid.
The annotation-mean analysis has the same interpretation. Differences use
unrounded results. This supplement leaves the original study unchanged.

All quality metrics below are percentages. The Dense + reranking latency is a
per-question sum of separately measured stages. Other latencies are archived
end-to-end measurements. See limitations below before comparing timings.

## Validation · post hoc comparison

| Method | R@5 | Mean-ref R@5 | R@20 | P@5 | Hit@5 | nDCG@5 | MRR@20 | Mean ms | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 44.97 | 39.92 | 81.01 | 11.38 | 52.75 | 31.64 | 33.95 | 0.100 | 0.093 | 0.163 |
| Dense | 59.96 | 55.01 | 90.48 | 15.84 | 67.92 | 43.94 | 45.48 | 12.502 | 12.405 | 14.556 |
| Hybrid | 57.64 | 52.64 | 90.15 | 14.63 | 65.37 | 42.30 | 43.73 | 12.304 | 12.216 | 14.135 |
| Hybrid + reranking | 67.20 | 61.75 | 90.15 | 17.64 | 75.57 | 52.43 | 53.12 | 172.740 | 163.246 | 265.071 |
| Dense + reranking | 67.45 | 61.78 | 90.48 | 17.64 | 75.84 | 52.45 | 53.29 | 269.775 | 255.082 | 421.885 |

Exploratory paired Recall@5 differences in percentage points, Dense + reranking minus comparator.

| Comparator | Maximum Δ [95% CI] | Mean Δ [95% CI] |
|---|---:|---:|
| Dense | +7.49 [+4.59, +10.42] | +6.77 [+4.05, +9.51] |
| Hybrid + reranking | +0.24 [-1.04, +1.56] | +0.03 [-1.18, +1.26] |

745 questions from 268 papers. All candidate sets and Recall@20 values matched Dense. Passage-tail truncation affected 6 of 14,796 pairs. Mean incremental reranking time was 257.273 ms. Split execution took 193.16 s excluding shared model initialization.

## Test · post hoc comparison

| Method | R@5 | Mean-ref R@5 | R@20 | P@5 | Hit@5 | nDCG@5 | MRR@20 | Mean ms | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 44.66 | 37.49 | 79.51 | 12.03 | 52.74 | 32.60 | 35.06 | 0.165 | 0.152 | 0.269 |
| Dense | 63.89 | 55.24 | 90.84 | 17.81 | 71.85 | 50.03 | 51.50 | 19.335 | 18.915 | 23.228 |
| Hybrid | 57.60 | 49.51 | 89.43 | 15.56 | 66.45 | 44.39 | 46.93 | 19.544 | 18.952 | 23.097 |
| Hybrid + reranking | 68.86 | 60.46 | 89.43 | 18.88 | 77.33 | 55.54 | 57.05 | 264.649 | 253.867 | 389.125 |
| Dense + reranking | 68.94 | 60.58 | 90.84 | 18.98 | 77.42 | 55.67 | 57.21 | 278.043 | 259.506 | 464.308 |

Exploratory paired Recall@5 differences in percentage points, Dense + reranking minus comparator.

| Comparator | Maximum Δ [95% CI] | Mean Δ [95% CI] |
|---|---:|---:|
| Dense | +5.05 [+2.63, +7.51] | +5.34 [+3.08, +7.61] |
| Hybrid + reranking | +0.08 [-1.06, +1.20] | +0.11 [-0.88, +1.11] |

1,094 questions from 393 papers. All candidate sets and Recall@20 values matched Dense. Passage-tail truncation affected 4 of 21,693 pairs. Mean incremental reranking time was 258.708 ms. Split execution took 285.08 s excluding shared model initialization.

## Protocol and limitations

This exploratory experiment was proposed **after** reviewing the original test
results. Dense had higher Recall@20 than Hybrid on both splits. The question
was whether those extra candidates would improve Recall@5 after applying the
same cross-encoder. The original [four-method study](phase5_test.md) and
[frozen configuration](phase5_freeze.json) remain separate. Neither split
provides independent confirmation of this post hoc hypothesis.

The supplementary runner verifies the original results hashes and consumes
each saved Dense top-20 parent list, including short lists. It selects every
child in original paper order and runs the pinned MiniLM cross-encoder on the
entire pool, even where Hybrid selected some of the same children. The frozen
reranking function uses CPU float32, four threads, length-sorted batches of
16 and passage-tail truncation to 512 pair tokens. Maximum child logit ranks
each parent, with ties resolved by section and paragraph position. No embeddings
or original rankings were regenerated. Gold sets enter only after ranking.

Scores are percentages, macro-averaged by question. The primary column uses
the maximum over complete annotations per metric. Mean-ref averages references
instead. The summaries include all 21 metrics for each policy. Exploratory
95% percentile intervals resample whole papers in pairs, keeping question
weights, with 10,000 draws and seed 20261223. They are pointwise and unadjusted.
Intervals containing zero establish neither superiority nor equivalence.

The four original latency rows come from their own archived runs. Dense +
reranking latency is **estimated** by adding each question's original measured
Dense time (including encoding and parent ranking) to its newly measured
incremental time (candidate filtering, all pair inference, maximum pooling and
sorting). Percentiles use these per-question sums. One warmup per split, model
loading, index I/O, scoring against gold and file writing are excluded from
per-query timings. No Dense stage was rerun. Different run conditions limit
direct timing comparisons, especially on validation. These estimates cannot
substitute for a single simultaneous benchmark.

## Reproduction and reuse

Use the [Phase 5 environment](README.md), cached models and original output
directories from commit `7b9dbf7`'s run. Keep the original rankings and indexed
passages in place. The first command skips completed supplementary splits,
verifies their checksums and refuses to overwrite partial output.

```sh
export HF_HUB_OFFLINE=1 PYTHONPATH=data/qasper/pilot-deps
python3 -Bu src/evaluation/qasper_dense_rerank.py
python3 -Bu -m unittest discover -s tests -p 'test_qasper_supplement.py' -v
```

Under the ignored `data/qasper/retrieval/exploratory_dense_rerank/` directory,
each split contains `summary.json` and `results.jsonl`. Join by split, paper and
question ID. The new method key is `dense_rerank`. Parent rankings, aligned
scores, child IDs and logits support later evidence selection. Gold mappings
and reference-based scores must stay out of generation prompts.

All three supplementary tests passed. They checked preservation of the source
rankings and both splits, including all 1,839 pool memberships, child IDs, maximum
logits, ranks, timing sums and Recall@20 values. Independent gold-rank calculations
reproduced all 21 metrics under both policies. A separate paper-multiplicity
calculation reproduced the paired intervals.
