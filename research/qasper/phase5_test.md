# Phase 5 · Held-out QASPER retrieval

Hybrid + reranking had the highest test Recall@5 (68.86%). Dense reached 63.89%
at 19.34 ms mean latency. The reranked system gained 4.97 percentage points
over dense at 13.7 times its mean latency. This last comparison is descriptive.
BM25 was fastest at 0.165 ms. Hybrid alone trailed dense by 6.29 points on
test, with a 95% interval excluding zero. Its validation interval included zero.
The Recall@5 ordering persisted under annotation averaging. Differences use
unrounded estimates. The evidence concerns this fixed configuration and corpus.

## Annotation maximum

Each cell gives validation / test in percent. All columns use question macro-averages.

| Metric | BM25 | Dense | Hybrid | Hybrid + reranking |
|---|---:|---:|---:|---:|
| Recall@1 | 14.43 / 16.58 | 21.09 / 29.14 | 22.20 / 25.47 | 30.43 / 34.90 |
| Recall@3 | 33.04 / 33.65 | 47.24 / 52.30 | 44.72 / 46.71 | 55.54 / 57.50 |
| Recall@5 | 44.97 / 44.66 | 59.96 / 63.89 | 57.64 / 57.60 | 67.20 / 68.86 |
| Recall@10 | 63.29 / 62.24 | 77.08 / 76.80 | 73.24 / 72.74 | 81.86 / 81.55 |
| Recall@20 | 81.01 / 79.51 | 90.48 / 90.84 | 90.15 / 89.43 | 90.15 / 89.43 |
| Precision@1 | 17.99 / 19.93 | 27.52 / 35.47 | 26.98 / 31.54 | 35.70 / 41.68 |
| Precision@3 | 13.78 / 14.56 | 20.54 / 22.85 | 18.34 / 20.08 | 23.36 / 25.08 |
| Precision@5 | 11.38 / 12.03 | 15.84 / 17.81 | 14.63 / 15.56 | 17.64 / 18.88 |
| Precision@10 | 8.32 / 8.93 | 10.56 / 11.37 | 9.89 / 10.55 | 11.18 / 12.02 |
| Precision@20 | 5.86 / 6.21 | 6.70 / 7.33 | 6.60 / 7.11 | 6.60 / 7.11 |
| Hit@1 | 17.99 / 19.93 | 27.52 / 35.47 | 26.98 / 31.54 | 35.70 / 41.68 |
| Hit@3 | 39.60 / 39.95 | 55.44 / 60.79 | 52.08 / 54.75 | 63.89 / 65.81 |
| Hit@5 | 52.75 / 52.74 | 67.92 / 71.85 | 65.37 / 66.45 | 75.57 / 77.33 |
| Hit@10 | 71.28 / 70.75 | 83.76 / 83.55 | 81.07 / 80.71 | 88.05 / 88.39 |
| Hit@20 | 86.04 / 86.11 | 94.77 / 94.97 | 94.77 / 94.33 | 94.77 / 94.33 |
| nDCG@1 | 17.99 / 19.93 | 27.52 / 35.47 | 26.98 / 31.54 | 35.70 / 41.68 |
| nDCG@3 | 26.81 / 28.15 | 39.04 / 45.37 | 37.02 / 40.00 | 47.77 / 50.97 |
| nDCG@5 | 31.64 / 32.60 | 43.94 / 50.03 | 42.30 / 44.39 | 52.43 / 55.54 |
| nDCG@10 | 37.81 / 38.67 | 49.64 / 54.58 | 47.72 / 49.57 | 57.44 / 60.06 |
| nDCG@20 | 42.88 / 43.61 | 53.63 / 58.70 | 52.59 / 54.49 | 59.99 / 62.51 |
| MRR@20 | 33.95 / 35.06 | 45.48 / 51.50 | 43.73 / 46.93 | 53.12 / 57.05 |

Paired Recall@5 differences and pointwise 95% intervals in percentage points.

| First minus second | Validation | Test |
|---|---:|---:|
| Dense − BM25 | +14.99 [+10.91, +19.05] | +19.23 [+15.72, +22.68] |
| Hybrid − BM25 | +12.67 [+9.66, +15.68] | +12.95 [+10.45, +15.40] |
| Hybrid − Dense | -2.32 [-5.38, +0.71] | -6.29 [-8.94, -3.63] |
| Hybrid + reranking − Hybrid | +9.56 [+6.68, +12.43] | +11.26 [+8.76, +13.91] |

## Annotation mean sensitivity

Each cell gives validation / test in percent. All columns use question macro-averages.

| Metric | BM25 | Dense | Hybrid | Hybrid + reranking |
|---|---:|---:|---:|---:|
| Recall@1 | 12.44 / 12.80 | 17.69 / 23.21 | 19.08 / 19.83 | 26.02 / 27.76 |
| Recall@3 | 28.93 / 27.36 | 42.41 / 43.72 | 40.08 / 39.03 | 50.14 / 48.59 |
| Recall@5 | 39.92 / 37.49 | 55.01 / 55.24 | 52.64 / 49.51 | 61.75 / 60.46 |
| Recall@10 | 58.20 / 54.26 | 72.52 / 69.61 | 68.23 / 65.43 | 77.35 / 74.66 |
| Recall@20 | 77.31 / 73.09 | 88.04 / 86.64 | 87.35 / 84.77 | 87.35 / 84.77 |
| Precision@1 | 15.41 / 15.77 | 23.18 / 28.88 | 23.15 / 25.21 | 30.49 / 33.83 |
| Precision@3 | 12.05 / 11.86 | 18.10 / 19.01 | 16.31 / 16.86 | 20.70 / 20.77 |
| Precision@5 | 10.04 / 9.99 | 14.19 / 14.90 | 13.23 / 13.09 | 15.88 / 15.95 |
| Precision@10 | 7.47 / 7.47 | 9.63 / 9.71 | 8.91 / 8.98 | 10.18 / 10.35 |
| Precision@20 | 5.28 / 5.25 | 6.14 / 6.33 | 6.01 / 6.13 | 6.01 / 6.13 |
| Hit@1 | 15.41 / 15.77 | 23.18 / 28.88 | 23.15 / 25.21 | 30.49 / 33.83 |
| Hit@3 | 34.97 / 33.19 | 50.18 / 52.13 | 47.00 / 46.93 | 57.94 / 56.51 |
| Hit@5 | 47.09 / 45.35 | 63.13 / 63.74 | 60.78 / 58.31 | 70.76 / 69.51 |
| Hit@10 | 66.49 / 63.19 | 80.47 / 77.74 | 76.89 / 74.42 | 85.15 / 83.02 |
| Hit@20 | 83.24 / 80.91 | 93.29 / 92.18 | 92.95 / 91.12 | 92.95 / 91.12 |
| nDCG@1 | 15.41 / 15.77 | 23.18 / 28.88 | 23.15 / 25.21 | 30.49 / 33.83 |
| nDCG@3 | 23.45 / 22.75 | 34.50 / 37.84 | 32.87 / 33.15 | 42.51 / 42.78 |
| nDCG@5 | 27.92 / 26.96 | 39.49 / 42.57 | 38.08 / 37.39 | 47.31 / 47.65 |
| nDCG@10 | 34.17 / 32.78 | 45.50 / 47.57 | 43.49 / 42.91 | 52.64 / 52.70 |
| nDCG@20 | 39.60 / 38.07 | 49.99 / 52.46 | 48.94 / 48.46 | 55.61 / 55.70 |
| MRR@20 | 30.49 / 29.62 | 41.14 / 44.62 | 39.70 / 40.32 | 48.12 / 49.36 |

Paired Recall@5 differences and pointwise 95% intervals in percentage points.

| First minus second | Validation | Test |
|---|---:|---:|
| Dense − BM25 | +15.09 [+11.34, +18.85] | +17.74 [+14.55, +20.88] |
| Hybrid − BM25 | +12.71 [+9.92, +15.53] | +12.02 [+9.80, +14.24] |
| Hybrid − Dense | -2.38 [-5.32, +0.47] | -5.72 [-8.12, -3.28] |
| Hybrid + reranking − Hybrid | +9.12 [+6.36, +11.83] | +10.95 [+8.62, +13.34] |

## End-to-end latency

Milliseconds per question, validation / test.

| Method | Mean | Median | p95 |
|---|---:|---:|---:|
| BM25 | 0.100 / 0.165 | 0.093 / 0.152 | 0.163 / 0.269 |
| Dense | 12.502 / 19.335 | 12.405 / 18.915 | 14.556 / 23.228 |
| Hybrid | 12.304 / 19.544 | 12.216 / 18.952 | 14.135 / 23.097 |
| Hybrid + reranking | 172.740 / 264.649 | 163.246 / 253.867 | 265.071 / 389.125 |

## Test run and checks

All 1,094 questions from 393 papers completed across four methods (4,376 rankings).
There were 2,433 complete annotations, with multiple complete annotations for 930
questions. Sixty questions had fewer than 20 parents. One had constant BM25 scores.
Four of 21,702 cross-encoder pairs required tail truncation. No failures occurred.

All ten tests passed. A separate audit reconstructed every ranking from unit scores
and original positions, recomputed the 21 metrics under both aggregation policies
from gold ranks, checked macro-averages and latencies and independently reproduced
the paired intervals using paper multiplicities. Hybrid and reranking candidate
sets matched on all 1,094 questions, including short lists. Thus reranking can
change nDCG@20 but cannot change Recall@20. All prior output hashes matched.

Runner time was 336.30 s including 0.79 s model initialization, 1.19 s index load,
0.34 s warmup and 333.25 s in the question loop. The validation loop took 147.69 s.
Elapsed time excludes module imports and final summary serialization. Test process
CPU time was 677.13 s (summed user and system, including imports), peak RSS 1.455 GiB,
four CPU threads, float32. Test JSONL and summary total 16,492,476 logical bytes.
Validation CPU time and peak RSS were not recorded. Test results JSONL SHA-256
`8c8e0d72d30245e36ef0654865374b56e134fe89a4b9d756099bc65c237b8853`.

## Test examples

First single-reference, single-paragraph examples in source order for the
respective top-five outcomes. Numbers are gold ranks.

| Question (abbreviated) | Gold ID | BM25 | Dense | Hybrid | Reranked |
|---|---|---:|---:|---:|---:|
| What metrics are used for evaluation? | 2003.11687_7_1 | 7 | >20 | 19 | 1 |
| Comparing naive and learned encoder representations | 1707.06519_11_0 | 3 | 5 | 3 | 6 |
| Are their methods fully supervised? | 1611.06322_0_3 | 19 | >20 | >20 | >20 |

The first illustrates recovery from deep in the pool, the second a top-five
regression, and the third evidence absent from the reranker's candidate set.

## Protocol and scope

Commit `ece1db8` recorded [the freeze](phase5_freeze.json) from `c6f3e15` before
test question access. The frozen source digest covers ranking, model encoding,
fusion, reranking, metric definitions, timing boundaries and bootstrap functions.
The [validation protocol](phase5.md) applies unchanged. Every method operates on the
same paper-local index with maximum child pooling, original positional tie breaks,
top-20 parents, equal-weight RRF (60) and the pinned models. The cross-encoder
scores every child of those hybrid candidates. It truncates only the passage tail.
Retrieval calls are timed independently with rotating order and one warmup per method.

Of 1,451 test questions, Phase 3 excluded 79 unanimously unanswerable, 164 mixed
and 114 without a complete text evidence annotation. The remaining 1,094 all ran.
Gold data entered scoring only after retrieval. The primary metric is macro Recall@5
using per-metric annotation maxima. Mean annotation scores assess sensitivity.
Precision uses requested k even with short lists. Reciprocal rank is zero on a
top-20 miss. Paired percentile intervals draw whole papers with replacement
10,000 times (seed 20261223), retaining all question weights. No correction for
multiple comparisons was applied. Other metrics and split differences are descriptive.

## Integrity and limitations

The initial freeze guard matched its own source string and stopped before test
access. Correcting the source boundaries verified the original hash. During the run
the manifest loop's variable was renamed to avoid shadowing the requested split
on future validation calls. The running process had selected test as requested.
The audit checks every question, source unit and gold mapping in order and tests
both split selections. No ranking or metric code changed. The existing validation
and pilot files are protected by checksums and an output-directory guard.

Results describe questions with complete body-text evidence. They do not measure
abstention or figure-only QA. Maxima can benefit questions with more references
and long paragraphs with multiple windows. Reranking cannot recover parents absent
from the hybrid pool. CPU timings reflect one run per split with resident indexes.
Machine load can differ across runs. No answer-quality inference follows from
these retrieval scores.

## Reproduction and reuse

Use the [Phase 4 offline environment](README.md) and cached models from the
[validated configuration](phase5_freeze.json). On the original Mac use the
ignored symlink directory shown below. Omit PYTHONPATH with rank-bm25 installed
in the same Python environment. For a fresh reproduction use a separate copy
with the prepared data, indexes and original pilot and validation outputs and
an absent test output directory. The runner refuses to replace previous results.

```sh
export HF_HUB_OFFLINE=1 PYTHONPATH=data/qasper/pilot-deps
python3 -Bu src/evaluation/qasper_retrieval.py --split test
python3 -Bu -m unittest discover -s tests -p 'test_qasper_*.py' -v
```

For an audit of existing results run only the unittest command with the same
environment. The ignored directory `data/qasper/retrieval/test/` contains
`summary.json` and `results.jsonl`. Each JSONL record stores the question ID,
paper ID, top-20 parent lists and aligned scores, raw child IDs and scores,
cross-encoder logits and dropped-token counts, gold references, timings and
metrics. For later generation join selected IDs to the prepared text or saved
units. Exclude gold mappings and scores against references from prompts.
The JSONL checksum includes timings and will vary on a new run.
