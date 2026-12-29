# Phase 6 · Held-out QASPER generation

Hybrid + reranking led the primary methods at 38.02 F1. It gained 3.78 points over
Hybrid RRF. The exploratory Dense + reranking result was 0.15 points higher than
reranked Hybrid, with a confidence interval spanning zero. This does not establish
superiority or equivalence. No human audit was conducted due to time constraints.

## Design and integrity

The [frozen configuration](phase6_frozen.json) was saved before execution from
the approved proposal at ea60462, changing only its status. SHA-256
b858e3dcb1c8419d9be1f45185eac2b294b8bab7a685ef78d95118f569273b18.
No test-driven tuning. All 1,094 eligible questions from 393 papers contributed
five answers each. D+R below is supplementary and post hoc throughout.
H+R is Hybrid + reranking. Results are percentages unless marked otherwise.

OpenRouter routed all generations to OpenAI (openai/gpt-4.1-mini, catalog
openai/gpt-4.1-mini-2025-04-14) and judgments to Google AI Studio
(google/gemini-2.5-flash-lite). Both used temperature zero and 256 output tokens.
The fixed concise-answer prompt received the question and S1–S5 in saved parent
rank order, each clipped on the right at 300 BGE tokens without redistribution.
Only the judge additionally received the answer. Request hashes matched reconstructed
allowlisted payloads for every attempt, excluding retrieval labels, gold mappings and
references. Prepared and ranking hashes matched. Every top-five mapping matched
the original within-paper ranking and each retrieval recall matched Phase 5.

## Answer quality

Maximum token F1 and exact match over normalized references after citation removal.
Abstentions and incomplete outputs score zero. Removing 39 questions with both
Boolean votes leaves 1,055 paired observations. No incomplete generations occurred
in any method, so valid-response and unconditional abstention rates coincide.

| Method | F1 | F1 excluding conflicts | EM | Citation validity | Abstain |
|---|---:|---:|---:|---:|---:|
| BM25 |29.18|29.27|6.67|81.90|17.73|
| Dense |36.63|37.06|8.78|90.31|9.05|
| Hybrid |34.24|34.48|7.77|88.73|10.79|
| H+R |38.02|38.40|8.87|93.88|5.94|
| D+R |38.17|38.50|9.05|93.42|5.76|

## Paired differences in F1 points

First method minus second. Percentile 95% intervals from 10,000 common paper
resamples with replacement, retaining paired questions and weighting questions
equally, seed 20261223. Pointwise intervals without multiplicity correction.
Differences use unrounded values. The H+R versus Dense difference is descriptive
because that contrast was outside the approved primary comparisons.

| Design | Comparison | Difference [95% CI] | Excluding conflicts [95% CI] |
|---|---|---:|---:|
| Primary | Dense − BM25 |7.45 [5.49, 9.39]|7.79 [5.83, 9.68]|
| Primary | Hybrid − BM25 |5.06 [3.56, 6.59]|5.20 [3.72, 6.70]|
| Primary | Hybrid − Dense |−2.39 [−3.96, −0.75]|−2.58 [−4.16, −0.99]|
| Primary | H+R − Hybrid |3.78 [2.15, 5.40]|3.93 [2.36, 5.50]|
| Exploratory | D+R − Dense |1.55 [0.09, 3.04]|1.44 [0.02, 2.95]|
| Exploratory | D+R − H+R |0.15 [−0.69, 1.05]|0.10 [−0.78, 1.01]|

## Retrieval and supplied coverage

Recall is the best fraction of an eligible annotation's gold paragraphs covered.
Supplied recall conservatively counts only paragraphs shown in full. A clipped
paragraph may still contain the needed text. Full means at least one complete
gold set was visible. Each method supplied 5,470 paragraph occurrences.

| Method | Recall@5 | Supplied recall | Clipped | Full cases | F1 full / other | Abstain full / other |
|---|---:|---:|---:|---:|---:|---:|
| BM25 |44.66|42.80|226|408|46.11 / 19.10|2.21 / 26.97|
| Dense |63.89|61.74|168|608|46.93 / 23.73|1.97 / 17.90|
| Hybrid |57.60|55.42|225|542|47.08 / 21.63|1.85 / 19.57|
| H+R |68.86|66.38|226|660|47.53 / 23.56|1.36 / 12.90|
| D+R |68.94|66.50|220|662|46.71 / 25.09|1.36 / 12.50|

Method ordering agreed between recall and F1. Reranking Hybrid increased recall by
11.26 points while F1 rose by 3.78 points. Full coverage coincided with higher F1
and less abstention in every condition. Question difficulty and annotation coverage
can affect both outcomes, so these conditional differences have no causal interpretation.

## LLM-assessed support and missing judgments

Citation validity counts recognized source IDs. LLM-assessed citation correctness
averages the supported fraction of distinct markers per response, with zero for
missing citations. LLM-assessed groundedness requires support for every material
claim across the supplied evidence. These measure different properties from F1.

Of 4,931 non-abstaining answers, 4,820 had valid judgments. The remaining 111
exhausted three attempts each. They retain F1, EM and citation validity, with null
semantic scores. All 539 abstentions receive zero unconditional support and are
excluded from answered-only scores. Observed pairs below include abstentions
on the left and only judged answers on the right. Missing judgments are omitted
only from these available-case estimates and may be nonrandom.

| Method | Judged | Failed | Grounded observed / answered | Citation correct observed / answered |
|---|---:|---:|---:|---:|
| BM25 |882|18|77.97 / 95.12|77.35 / 94.37|
| Dense |970|25|87.09 / 95.98|86.63 / 95.47|
| Hybrid |953|23|84.97 / 95.49|84.27 / 94.70|
| H+R |1008|21|90.40 / 96.23|89.80 / 95.60|
| D+R |1007|24|89.81 / 95.43|89.25 / 94.83|

Full-denominator bounds assign unresolved scores zero through one for grounding
and zero through citation validity for correctness. These are missing-data bounds,
not statistical intervals. All uses 1,094 questions per method.

| Method | Grounded all | Grounded answered | Citation correct all | Citation correct answered |
|---|---:|---:|---:|---:|
| BM25 |76.69–78.34|93.22–95.22|76.08–77.45|92.48–94.14|
| Dense |85.10–87.39|93.57–96.08|84.65–86.39|93.07–94.98|
| Hybrid |83.18–85.28|93.24–95.59|82.50–84.29|92.47–94.48|
| H+R |88.67–90.59|94.27–96.31|88.08–89.82|93.64–95.49|
| D+R |87.84–90.04|93.21–95.54|87.29–88.66|92.62–94.08|

Final failed checks comprised 98 invalid source-ID lists (including duplicate or
ineligible IDs), 10 inconsistent evidence bases and three inconsistent reasons.
All requests returned HTTP 200. Structured validation cannot detect every semantic
error. The validation judge accepted a proposed application to 55,000 discharge
summaries as completed work. No human ratings were collected, so neither judge
accuracy nor human agreement is established. Treat small support differences with
caution. The eligible subset also excludes many difficult or unanswerable cases.
Token overlap can penalize paraphrases and reward contradictory annotations.

## Representative cases

Question ID prefixes locate the records in results.jsonl.

* c30b0d6b, H+R. Asked the test set size, the model returned “359 samples [S1]”.
  Both references matched exactly and the judge accepted source support.
* cc8bcea4, Hybrid. Asked whether each image had one caption, it answered
  “No [S1] [S2]” against two Yes references despite full coverage. The judge
  found insufficient evidence for No.
* 8599d6d1, D+R. Asked whether mBERT was fine-tuned for each language, it
  answered “No[S1][S2]”. Conflicting Yes and No references yielded full F1
  while the judge found insufficient support. The sensitivity panel omits this case.

## Runtime and cost

Four concurrent workers took 2,852.71 seconds (47 minutes 33 seconds), excluding
preflight and offline verification. Mean and 95th percentile times below measure
generation requests in seconds and exclude judging and saved retrieval. Network
and provider load affect latency. Prices per million input/output tokens were
$0.40/$1.60 for generation and $0.10/$0.40 for judging. The preflight estimate
was $3.57 with $4.7974181 available. A persistent ledger reserved input byte
allowance plus framing and maximum output before each dispatch under the $4 cap.
All reservations settled. Zero transport failures. No assurance of bitwise model
repeatability on later provider calls.

| Method | Mean / p95 s | Input tokens | Output tokens | Generation USD |
|---|---:|---:|---:|---:|
| BM25 |1.410 / 2.634|830442|42352|0.3999|
| Dense |1.507 / 2.857|790794|48359|0.3937|
| Hybrid |1.461 / 2.579|844368|47308|0.4134|
| H+R |1.488 / 2.670|825811|50873|0.4070|
| D+R |1.505 / 2.713|818435|49520|0.3994|

| Stage | Calls | Input tokens | Output tokens | Logged USD |
|---|---:|---:|---:|---:|
| Generation |5470|4109850|238412|2.01349520|
| Judge including 222 retries |5153|5690085|369895|0.70733506|
| Total |10623|9799935|608307|2.72083026|

## Reproduction

From the repository root in the pilot environment with local prepared data,
saved Phase 5 rankings, cached tokenizer and the Phase 6 test cache, run offline.

```sh
python3 -Bu -m src.evaluation.qasper_heldout
python3 -Bu -m src.evaluation.qasper_replay
python3 -Bu -m unittest discover -s tests -p 'test_qasper_generation*.py'
python3 -Bu -m unittest discover -s tests -p 'test_qasper_protocol.py'
```

All 17 tests passed. Two offline passes verified request provenance, independent
F1 and EM, panel coverage, serialized records, aggregates and bootstrap results.
Local ignored data/qasper/generation/test contains requests.jsonl (reservations
and responses), per-stage cache files, run metadata, results.jsonl and summary.json.
Results SHA-256 is e83525d68cadf3b31497c43712b9d555f004307e1855b77d456e8c4a9753714e.
The paid command for an authorized fresh run or interrupted execution is
`python3 -Bu -m src.evaluation.qasper_heldout --execute`. Keep the journal and
cache together. Reconcile unsettled reservations before resuming. Completed
results need only the offline commands above.
