# Phase 6 · Validation generation pilot

**Development results only.** Higher evidence recall did not consistently yield
higher answer F1 in this sample. Hybrid + reranking retrieved the most evidence
and yielded the most fully supported answers per attempt. BM25 had the highest
lexical F1. Each question changes a binary rate by five percentage points.
The results do not establish method superiority or a causal effect of retrieval.

## Matched comparison

Twenty validation questions from twenty papers, with all five conditions per
question. All quality columns are percentages. R@5 comes from the saved rankings
for these same questions, before context clipping. Citation and support columns
here average over all 20 attempts. The last row is supplementary and post hoc.

| Context | R@5 | Answer F1 | EM | Valid citations | Correct citations | Grounded | Abstain | Incomplete | Mean generation s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 54.17 | 39.46 | 10 | 95 | 80 | 80 | 5 | 0 | 1.423 |
| Dense | 39.17 | 24.60 | 0 | 80 | 80 | 80 | 20 | 0 | 1.354 |
| Hybrid | 56.67 | 35.16 | 5 | 85 | 73.33 | 75 | 10 | 5 | 1.321 |
| Hybrid + reranking | 75.00 | 35.70 | 0 | 85 | 82.50 | 85 | 10 | 5 | 1.481 |
| Dense + reranking | 70.00 | 34.35 | 0 | 80 | 75 | 75 | 20 | 0 | 1.443 |

Conditional rates separate answer coverage from evidence quality. All 85
completed, non-abstaining answers used valid IDs. The judge labeled 80 fully
supported. The 13 abstentions and two length-limited answers received no credit.

| Context | Judged | Citation correctness among judged | Grounded among judged | Generator input / output tokens | Generator USD |
|---|---:|---:|---:|---:|---:|
| BM25 | 19 | 84.21% | 84.21% | 14,191 / 780 | 0.00692440 |
| Dense | 16 | 100% | 100% | 13,869 / 659 | 0.00660200 |
| Hybrid | 17 | 86.27% | 88.24% | 15,388 / 782 | 0.00740640 |
| Hybrid + reranking | 17 | 97.06% | 100% | 14,781 / 870 | 0.00730440 |
| Dense + reranking | 16 | 93.75% | 93.75% | 14,564 / 745 | 0.00701760 |

## Protocol and scoring

The runner samples 20 of 745 eligible question IDs sorted lexically using Python
Random(20261223), then shuffles the 100 jobs with that same random stream. It
verifies Phase 3 and Phase 5 file hashes and uses validation files exclusively.
No retrieval, embedding, test generation or model training occurred.
S1 through S5 map to the top five original parents in rank order. Each is
clipped from the right at 300 Phase 3 BGE content tokens, preserving raw text.
There is no redistribution. The 1,500-token ceiling covers source content only,
excluding labels, question and instructions. All 100 contexts had five parents.
21 of the 500 source occurrences were clipped. Provider token counts differ.

Only question text and numbered sources enter generation. The judge also gets
the raw answer. Neither prompt receives method identities, paper or paragraph
identifiers, reference answers, grades or gold mappings. Exact prompts and
the structured judge schema are in [the runner](../../src/evaluation/qasper_generation.py).
OpenRouter returned OpenAI for all generator calls and Google AI Studio for
all judge calls. Both used temperature zero. Limits were 128 output tokens for
openai/gpt-4.1-mini (catalog canonical openai/gpt-4.1-mini-2025-04-14) and
256 for google/gemini-2.5-flash-lite. Google exposed no finer snapshot here.
Model aliases and provider behavior may change. Temperature zero does not
guarantee identical responses.

- Answer scoring removes bracketed S-number citations, lowercases, deletes
  ASCII punctuation, removes English articles and collapses whitespace.
  Token F1 counts multiset overlap, scoring zero for no shared token.
  Extractive spans join with comma and space. Boolean answers become Yes or No.
  Take maximum F1 over all original answer references and normalized EM against
  any reference, then macro-average questions. This follows the
  [official evaluator](https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py)
  for substantive answers. Abstentions and malformed answers receive zero here.
- Only the normalized UNANSWERABLE sentinel counts as abstention. Length stops
  and empty or citation-only outputs are malformed. Neither is judged or credited.
  A verbal hedge without the sentinel is scored as an answer.
- Per answer, validity is the fraction of distinct parsed bracketed source
  markers that exactly match supplied IDs. Correctness is the fraction the
  judge accepts as supporting a claim or a substantive part of a joint claim.
  Malformed S-number markers and out-of-range IDs cannot earn credit. Missing
  markers score zero. Other unrecognized formats can escape the parser.
- Groundedness requires all material claims to follow from the supplied
  evidence, independently of citation placement or reference overlap.
  A judge must supply a Boolean, unique supported IDs drawn only from valid
  citations and a nonempty reason. Invalid verdicts retry up to twice, then
  stop the run. Judge reasons are not human labels.

## Inspection of actual decisions

- **Correct and grounded.** BM25 gave “14 participants[S5]” for EEG subject
  count. S5 explicitly reports 14 participants. F1 and EM were 1.
- **Incorrect and unsupported.** BM25 named convolutional and recurrent neural
  networks as comparisons. S4 lists applications in background literature.
  The reference comparators include MLP, Eusboost and MWMOTE. F1 was zero.
- **Grounded with zero F1.** Hybrid returned “Inception v3[S1]” for an image
  encoder. S1 explicitly states that architecture, while references use CNN
  and LSTM. The lexical metric cannot resolve the different specificity.
- **Exact and unsupported.** Hybrid answered “No[S5][S2]” about whether the
  same methods performed best on arXiv and Wikipedia. One reference says Yes
  and another No. The judge found no supporting comparison. EM was still 1.
- **Reliability concern.** For a statistical significance question, the judge
  rejected BM25's answer while explaining that the answer was consistent
  with the sources. In another case it accepted a proposed use of 55,000 MIMIC
  summaries as data actually used. Neither label was edited. A blinded human
  audit should cover disagreements, negative and positive labels, hedges and
  clipped passages. The single judge has no measured inter-rater reliability.

## Usage and planning

OpenRouter's public catalog was checked before billing. Rates per million
input/output tokens were USD 0.40/1.60 for [GPT-4.1 Mini](https://openrouter.ai/openai/gpt-4.1-mini)
and 0.10/0.40 for [Gemini 2.5 Flash Lite](https://openrouter.ai/google/gemini-2.5-flash-lite).
An initial canonical-ID mismatch stopped preflight before billing. The corrected
catalog check passed. The conservative byte-based estimate including 20%
allowance was USD 0.2754222. Actual OpenRouter usage.cost totals follow.

| Stage | Calls | Input | Output | USD |
|---|---:|---:|---:|---:|
| Generation | 100 | 72,793 | 3,836 | 0.03525480 |
| Judging | 85 | 70,180 | 5,490 | 0.00913552 |
| Total | 185 | 142,973 | 9,326 | 0.04439032 |

Four workers completed generation and judging in 51.00 seconds, excluding
preflight and offline auditing. No API retries were needed. Scaling all five
conditions at observed throughput, prices and abstention mix gives the following
planning estimates. Model load, rate limits and response lengths can change them.

| Questions | Answers | Approximate USD | Minutes |
|---|---:|---:|---:|
| 300 | 1,500 | 0.67 | 12.75 |
| 1,094 | 5,470 | 2.43 | 46.49 |

Recommend all 1,094 eligible questions after review and fresh cost approval.
At these rates the additional cost over 300 is about USD 1.76. Full coverage
avoids sample selection variability and retains more papers for paired inference.
Pilot evidence is insufficient for a reliable power calculation. Before freezing
the next protocol, address the two length failures, calibrate the judge and
decide how to handle conflicting Boolean references. No test generation is enabled.

## Reproduction

Use Python 3.12.1 with httpx 0.28.1, python-dotenv 1.2.2, tokenizers 0.22.2 and
huggingface-hub 1.27.0. The BGE tokenizer must be cached. Use local validation
rankings and prepared records. No credentials are needed for the first two commands.

```sh
python3 -Bu src/evaluation/qasper_generation.py
python3 -Bu -m unittest discover -s tests -p 'test_qasper_generation.py' -v
```

All eight tests passed, including offline replay from the request cache. In a
fresh checkout with those inputs and a local OpenRouter credential, the paid
validation-only command is below. A completed summary prevents another run.

```sh
python3 -Bu src/evaluation/qasper_generation.py --execute
```

The ignored data/qasper/generation/validation_pilot directory holds config.json,
requests.jsonl, per-condition response caches, results.jsonl and summary.json.
Cache identity includes question, condition, stage and a request-body check.
Identical contexts across methods still receive distinct generations. A failed
job can resume from completed responses. Each invocation uses at most three
attempts per stage for retryable errors. Inspect ambiguous timeouts and the
journal before resuming because remote billing can precede local persistence.
The live spend stop at USD 0.47 allows a margin for concurrent requests.
