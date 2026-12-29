# Phase 5 · QASPER validation

Hybrid + reranking led on Recall@5 (67.20%) at 172.74 ms mean latency.
It gained 9.56 percentage points over hybrid. Dense scored 59.96% at 12.50 ms.
The hybrid-minus-dense interval spans zero. The ordering on Recall@5 persisted
when averaging annotations. Hybrid and reranking have identical recall at 20
because reranking can only reorder those candidates. Small dense and hybrid
timing differences in this single run should be treated as noise.

## Validation results

### Annotation maximum

All metrics are percentages. Columns in each group follow k = 1, 3, 5, 10, 20.

| Method | Recall | Precision | Hit | nDCG | MRR@20 |
|---|---|---|---|---|---:|
| BM25 | 14.43 / 33.04 / 44.97 / 63.29 / 81.01 | 17.99 / 13.78 / 11.38 / 8.32 / 5.86 | 17.99 / 39.60 / 52.75 / 71.28 / 86.04 | 17.99 / 26.81 / 31.64 / 37.81 / 42.88 | 33.95 |
| Dense | 21.09 / 47.24 / 59.96 / 77.08 / 90.48 | 27.52 / 20.54 / 15.84 / 10.56 / 6.70 | 27.52 / 55.44 / 67.92 / 83.76 / 94.77 | 27.52 / 39.04 / 43.94 / 49.64 / 53.63 | 45.48 |
| Hybrid | 22.20 / 44.72 / 57.64 / 73.24 / 90.15 | 26.98 / 18.34 / 14.63 / 9.89 / 6.60 | 26.98 / 52.08 / 65.37 / 81.07 / 94.77 | 26.98 / 37.02 / 42.30 / 47.72 / 52.59 | 43.73 |
| Hybrid + reranking | 30.43 / 55.54 / 67.20 / 81.86 / 90.15 | 35.70 / 23.36 / 17.64 / 11.18 / 6.60 | 35.70 / 63.89 / 75.57 / 88.05 / 94.77 | 35.70 / 47.77 / 52.43 / 57.44 / 59.99 | 53.12 |

### Annotation mean sensitivity

All metrics are percentages. Columns in each group follow k = 1, 3, 5, 10, 20.

| Method | Recall | Precision | Hit | nDCG | MRR@20 |
|---|---|---|---|---|---:|
| BM25 | 12.44 / 28.93 / 39.92 / 58.20 / 77.31 | 15.41 / 12.05 / 10.04 / 7.47 / 5.28 | 15.41 / 34.97 / 47.09 / 66.49 / 83.24 | 15.41 / 23.45 / 27.92 / 34.17 / 39.60 | 30.49 |
| Dense | 17.69 / 42.41 / 55.01 / 72.52 / 88.04 | 23.18 / 18.10 / 14.19 / 9.63 / 6.14 | 23.18 / 50.18 / 63.13 / 80.47 / 93.29 | 23.18 / 34.50 / 39.49 / 45.50 / 49.99 | 41.14 |
| Hybrid | 19.08 / 40.08 / 52.64 / 68.23 / 87.35 | 23.15 / 16.31 / 13.23 / 8.91 / 6.01 | 23.15 / 47.00 / 60.78 / 76.89 / 92.95 | 23.15 / 32.87 / 38.08 / 43.49 / 48.94 | 39.70 |
| Hybrid + reranking | 26.02 / 50.14 / 61.75 / 77.35 / 87.35 | 30.49 / 20.70 / 15.88 / 10.18 / 6.01 | 30.49 / 57.94 / 70.76 / 85.15 / 92.95 | 30.49 / 42.51 / 47.31 / 52.64 / 55.61 | 48.12 |

### Recall@5 paired differences in percentage points

| First minus second | Maximum Δ [95% CI] | Mean Δ [95% CI] |
|---|---:|---:|
| Dense − BM25 | +14.99 [+10.91, +19.05] | +15.09 [+11.34, +18.85] |
| Hybrid − BM25 | +12.67 [+9.66, +15.68] | +12.71 [+9.92, +15.53] |
| Hybrid − Dense | -2.32 [-5.38, +0.71] | -2.38 [-5.32, +0.47] |
| Hybrid + reranking − Hybrid | +9.56 [+6.68, +12.43] | +9.12 [+6.36, +11.83] |

### Per-question latency in milliseconds

| Method | Mean | Median | p95 |
|---|---:|---:|---:|
| BM25 | 0.100 | 0.093 | 0.163 |
| Dense | 12.502 | 12.405 | 14.556 |
| Hybrid | 12.304 | 12.216 | 14.135 |
| Hybrid + reranking | 172.740 | 163.246 | 265.071 |

## Run checks and examples

The first 12 eligible questions (five papers) took 2.34 s in the pilot loop,
projecting 145.28 s for validation. No settings changed. The full run included
745 questions from 268 papers and 1,230 complete annotations. 477 questions
had multiple complete annotations. All four methods finished every question.
40 questions had fewer than 20 parents. One had constant BM25 scores. Seven
of 14,804 reranked pairs lost passage-tail tokens. Body-only eligibility limits
generalization to visual, ambiguous and unanswerable cases. Max pooling gives
longer parents more scoring opportunities. These validation results are exploratory.

| Validation example | Gold paragraph | BM25 rank | Dense | Hybrid | Reranked |
|---|---|---:|---:|---:|---:|
| Testing common language pairs | 1611.04798_8_0 | 13 | 7 | 7 | 5 |
| Automatic demographic or linguistic detection | 1612.06685_5_1 | 2 | 5 | 2 | 11 |
| Which predictive model was built? | 1609.00425_3_3 | >20 | 7 | 16 | 7 |

These illustrate a top-five rescue, a regression and a shared miss. They are
the first examples in source order for the respective top-five hit patterns.

Runtime was 148.89 s from runner entry, including 0.36 s model initialization,
0.47 s index loading, 0.20 s warmup and 147.69 s in the question loop.
Scaling that loop by 1,094/745 gives about 217 s for test plus setup.
Paper and passage lengths may change this estimate. Test evaluation is pending.

Six tests passed. Five cover hand-calculated metrics, annotation aggregation,
ties, parent pooling, fusion depth, pair truncation and clustered bootstrap.
The sixth checks all saved rankings, scores, references and metrics after the run.
The initial synthetic reranking fixture lacked row IDs and was corrected before pilot.
Validation results JSONL SHA-256 was `953da7de924ce3853765a4d5b7b5c492c30a94036bb14a2574cb339aed58f3c4`.
Elapsed times make rerun file hashes variable.

Files added are `src/evaluation/qasper_retrieval.py`, `tests/test_qasper_retrieval.py`
and this report. The research README links here.

## Protocol

The runner uses Phase 3 eligibility and verifies the validation question checksum,
Phase 4 manifest tree and selected shard hashes. All methods receive only the raw
question and its paper's index. Gold lookup follows retrieval. Of 1,005 validation
questions, 60 were unanswerable, 75 had mixed votes and 125 lacked a complete
answerable text evidence set. Only complete annotations count for the remaining
745 questions. No test questions were read.

- BM25 uses the stored per-paper Okapi state and Phase 4 tokenizer (k1 1.5,
  b 0.75, epsilon 0.25). Dense uses exact dot products of normalized BGE
  vectors with the Phase 4 query instruction. BGE revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` uses CLS pooling.
- Both take maximum child score per parent. Ties at every stage favor earlier
  section then paragraph index. Equal-weight RRF sums 1/(60 + one-based rank)
  over each method's first 20 unique parents. Missing ranks contribute zero.
- Hybrid + reranking uses `cross-encoder/ms-marco-MiniLM-L-6-v2` revision
  `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Every child of each top-20 hybrid
  parent is scored. The highest raw logit determines the parent score. Input is
  CLS, unprefixed question, SEP, passage, SEP with BERT segment IDs. Only the
  passage tail can be cut to fit 512 tokens. An overlong question stops the run.
  Pairs are length-sorted within each question, dynamically padded and batched
  by 16. Both models run offline in CPU float32 inference mode, four Torch threads.
- Each annotation defines a separate set of distinct paragraph IDs. Recall divides
  hits by set size, precision divides by requested k even for short lists, and
  Hit is binary. Binary nDCG discounts rank r by 1/log2(r+1) and normalizes by
  the ideal top k. Reciprocal rank is zero on a top-20 miss. Each metric takes
  its own annotation maximum, then averages questions equally. Sensitivity
  replaces the maximum with the annotation mean. The maximum may favor questions
  with more references and different metrics can select different references.
- Paired percentile intervals use 10,000 draws (NumPy default_rng seed 20261223).
  Sample as many papers as observed with replacement, carrying all their questions
  and multiplicities into each question-weighted mean. Each draw is shared across
  methods. Only Recall@5 has inferential comparisons. Intervals are pointwise,
  without multiple-comparison adjustment.
- One untimed warmup question per method precedes measurement. The first method
  rotates by question. Each timed call independently tokenizes, scores, aggregates
  and ranks, including query encoding, fusion and reranking where applicable.
  Index loading, startup, metrics, consistency checks and result writing are
  outside per-call latency. The validation loop includes scoring metrics and
  writing JSONL. Timings omit interpreter and module imports and vary by machine.

## Reproduction and artifacts

Start at the repository root with the Phase 4 cache and pinned dependencies
in [the research README](README.md), plus the cached reranker snapshot above.
The commands use this Mac's existing rank-bm25 symlink workaround. Omit the
PYTHONPATH assignment in an environment with rank-bm25 0.2.2 installed directly.

```sh
export HF_HUB_OFFLINE=1 PYTHONPATH=data/qasper/pilot-deps
python3 -Bu -m unittest discover -s tests -p 'test_qasper_retrieval.py' -v
python3 -Bu src/evaluation/qasper_retrieval.py --pilot
python3 -Bu src/evaluation/qasper_retrieval.py
python3 -Bu -m unittest discover -s tests -p 'test_qasper_retrieval.py' -v
```

The runner overwrites local outputs under `data/qasper/retrieval/{pilot,validation}/`.
Archive prior runs before repeating. Each `summary.json` includes configuration,
timing, revisions, hashes, metrics and comparisons. In `results.jsonl`, each question
stores complete annotation mappings, top-20 parent lists with aligned scores,
latencies, best and mean metrics, and every unit's BM25 and dense scores.
Reranked units also have logits and dropped-token counts. Join chunk IDs to
Phase 4 units, or parent IDs to prepared paragraphs, for later generation.
Keep gold mappings out of generation inputs. Both output directories are ignored
by Git. The validation runner has no test-split mode.
