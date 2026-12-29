# Phase 6 protocol proposal and validation check

Pending review. No held-out generation. The [machine-readable proposal](phase6_proposed.json)
pins the request templates, corpus and ranking digests, parameters and contrasts.
Its SHA-256 is 137ea944c612e22f5813671cb757fd406ee9b536d5ad948847c3954b0e76de6a.
The executable entry point is validation-only.

## Development results

Five deliberately selected pilot questions stress conflicting Boolean votes, output length,
proposed dataset use, significance and a participant count. Each has five conditions.
These cases informed the rubric and cannot estimate comparative performance.
Values are percentages except the last column. Each pair under support uses all outputs
then valid non-abstaining answers. Abstention pairs use all outputs then valid outputs.
The next pair stratifies abstention by complete versus incomplete supplied gold coverage.

| Method | F1 | F1 without conflict | Grounded | Citation correctness | Abstain | Abstain by coverage | Retrieved / fully shown | Clipped / 25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 |46.34|32.92|80 / 80|80 / 80|0 / 0|0 / 0|20 / 20|3|
| Dense |18.33|22.92|60 / 100|60 / 100|40 / 40|0 / 50|20 / 20|3|
| Hybrid RRF |35.78|19.73|60 / 75|60 / 75|20 / 20|0 / 33.33|40 / 40|5|
| Hybrid + reranking |36.34|20.43|60 / 75|60 / 75|20 / 20|25 / 0|80 / 80|2|
| Dense + reranking (exploratory) |18.33|22.92|60 / 100|60 / 100|40 / 40|0 / 100|60 / 60|2|

All 25 answers completed normally, longest 142 tokens. Six abstained (24%).
One of 11 abstained with complete coverage and five of 14 otherwise.
Groundedness and mean citation correctness coincided here at 64% overall and
84.21% among 19 answers. Fifteen of 125 paragraph occurrences were shortened.
No complete gold set was lost to clipping here.

Three unsupported No answers received full F1 against conflicting references.
Excluding that question leaves four per method. The judge still accepted a proposed
application to 55,000 discharge summaries as data already used. Structural checks cannot
verify semantic entailment, the exact claim number or every partial citation attribution.
Keep original judgments and report discrepancies independently. Use separate copies
of Blinded_review.xlsx per reviewer, rating the answer and each source independently.
The 125 shuffled cases combine 100 original and 25 refined outputs with repeated
questions. Keep private_audit_key.json separate until ratings are locked.
Report agreement by protocol version and inspect disagreements before drawing conclusions.

## Proposed held-out procedure

* Require all 1,094 eligible questions with five distinct conditions each, matching
  input digests, same-paper mappings and complete paired results before analysis.
  Read the saved top five unique parents in rank order, S1 through S5. Keep the first
  300 BGE tokens each with no redistribution. Store original and displayed lengths,
  source text, clipping flags and IDs. Coverage is maximum recall over complete
  annotation sets at top five and again counting only fully displayed paragraphs.
  This conservative proxy can miss supporting spans in clipped text. It is separate
  from the original retrieval evaluation.
* Send only question and sources to GPT-4.1 Mini and add the answer for Gemini
  2.5 Flash Lite. OpenRouter, temperature zero, 256 output tokens each.
  Only the judge sees the reason schema. Positive decisions require supported and
  nonempty basis. Negatives require a failure category, empty basis and positive
  claim position. Derive explanations from these fields. Reject inconsistent outputs.
* Remove citation markers and maximize normalized token F1 across all references.
  Report EM separately. Repeat after excluding questions with both true and false
  Boolean annotations across the entire paired panel. Score abstentions and malformed
  outputs (abnormal finish or empty/punctuation-only answer) zero for correctness
  and support. Only normalized UNANSWERABLE on a valid response counts as abstention.
  Citation correctness averages each answer's supported fraction of distinct detected
  markers, counting invalid IDs against it and missing citations as zero. Grounding
  may use any supplied source. Leave empty conditional denominators undefined.
* For each specified F1 difference, resample whole papers with replacement, keeping
  questions paired and weighting each question equally. Use 10,000 common draws,
  seed 20261223, percentile 95% intervals, on both panels. Four primary contrasts
  and two exploratory contrasts are pointwise with no multiplicity correction.
* Reserve a separate test cache after approval. Use four workers, request hashes,
  atomic response files, append-only usage logs and up to three attempts per stage
  per invocation. Stop on unresolved failures and reconcile uncertain billing before
  resume. Verify model catalog, price, cached payloads, source alignment, result
  hashes and offline score replay. Record provider and returned model per request.
  Provider routing and model updates can affect repeats.

## Costs and verification

Preflight estimates were $0.096702 initially and $0.097614 after revision using
a conservative byte proxy with margin. The first judge format required verbatim
unsupported text and stopped after repeated paraphrases. Seven generator responses
were reused unchanged. Six superseded judge calls cost $0.00077798. The revised
run used 25 OpenAI generations (23,533 input and 762 output tokens, $0.00971080)
and 19 Google AI Studio judgments (24,296 and 1,304, $0.00295120).
Total logged spend including superseded calls was $0.01343998. The resumed
invocation took 9.93 seconds, excluding the initial run and revision time.

At $0.40/$1.60 and $0.10/$0.40 per million input/output tokens respectively,
$0.012662 × 5,470 / 25 gives $2.77. Judging every answer at the observed
per-call mean gives $2.97, or $3.57 with 20% contingency. This is a planning
estimate from five questions, not a cap. Check prices and approve spending separately.

From the repository root with the pilot environment and local validation artifacts,
run the following offline checks. All 13 tests passed including cache replay of all
25 records and summary, original pilot checksums and paired resampling.
The local replay test skips if artifacts are absent.

```sh
python3 -Bu src/evaluation/qasper_protocol.py
python3 -Bu -m unittest discover -s tests -p 'test_qasper_generation.py'
python3 -Bu -m unittest discover -s tests -p 'test_qasper_protocol.py'
```

For a fresh paid validation check only, append --verify-online to the first command.
Existing completed runs exit without requests. The local directory
data/qasper/generation/refined_validation contains the journal, caches and results.
The results SHA-256 is 609fb0980bb4aa44a02c52e30cf955b0144bd87a3d77df2a49335a7e0791a2c0.
