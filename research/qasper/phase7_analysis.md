# Phase 7 · Integrated QASPER results and error analysis

**Hybrid + reranking led the four primary strategies on both evidence recall and
answer F1.** Dense alone retained most of that answer quality at about one
fourteenth of the retrieval latency. The clearest difference across methods
was how often the generator received a complete annotated evidence set.

This offline analysis joins the [retrieval](phase5_test.md), [post hoc](phase5_exploratory.md)
and [generation](phase6_test.md) records at commit `7a6536a`. All 1,094 eligible
questions from 393 held-out papers have five paired observations. The 5,470
outputs share a fixed generator, prompt and five-parent budget. They are repeated
measurements on the same questions. H+R means Hybrid RRF with reranking.
D+R* means Dense with reranking, an exploratory condition throughout.
Percentages use question macro-averages within methods.

## RQ1 · Which strategy retrieves supporting evidence most effectively?

H+R achieved the highest primary Recall@5, 68.86%. Reranking Hybrid raised
Recall@5 by 11.26 points while leaving its top-20 candidate pool unchanged.
Dense retrieved the most evidence at depth 20 among primary methods. Hybrid
fusion alone lost 6.29 points at depth five relative to Dense. Averaging recall
across annotations instead of taking the maximum retained the primary ordering.

| Method | Recall@5 | Mean-ref R@5 | Recall@20 | P@5 | Hit@5 | nDCG@5 | MRR@20 | Supplied recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 |44.66|37.49|79.51|12.03|52.74|32.60|35.06|42.80|
| Dense |63.89|55.24|90.84|17.81|71.85|50.03|51.50|61.74|
| Hybrid |57.60|49.51|89.43|15.56|66.45|44.39|46.93|55.42|
| H+R |68.86|60.46|89.43|18.88|77.33|55.54|57.05|66.38|
| D+R* |68.94|60.58|90.84|18.98|77.42|55.67|57.21|66.50|

![Figure 1. Maximum annotation recall at five](phase7/retrieval.png)

## RQ2 · How does retrieval strategy affect answer quality and support?

H+R achieved 38.02 maximum-reference token F1. Reranking Hybrid raised F1
by 3.78 points and reduced abstention from 10.79% to 5.94%. Dense outperformed
Hybrid by 2.39 F1 points. The ranking persisted after removing 39 questions
with conflicting Boolean votes. No generations were incomplete.
LLM-assessed support improved most clearly across all outputs. Among answered
cases, the groundedness ranges overlap substantially across primary methods.

| Method | F1 | F1 without conflicts | Exact match | Citation validity | Abstention | Retrieval ms | Generation s |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 |29.18|29.27|6.67|81.90|17.73|0.165|1.410|
| Dense |36.63|37.06|8.78|90.31|9.05|19.335|1.507|
| Hybrid |34.24|34.48|7.77|88.73|10.79|19.544|1.461|
| H+R |38.02|38.40|8.87|93.88|5.94|264.649|1.488|
| D+R* |38.17|38.50|9.05|93.42|5.76|278.043|1.505|

![Figure 2. Maximum-reference answer F1](phase7/answers.png)

## Paired comparisons and individual reversals

Differences are first minus second in percentage points. Intervals are the
archived pointwise 95% paired paper-cluster bootstrap intervals, 10,000 draws,
without multiplicity adjustment. The last column counts questions with higher,
equal and lower F1 for the first method. No additional hypothesis tests were run.

| Contrast | Recall@5 difference [95% CI] | F1 difference [95% CI] | Wins / ties / losses |
|---|---:|---:|---:|
| Dense − BM25 |19.23 [15.72, 22.68]|7.45 [5.49, 9.39]|519 / 213 / 362|
| Hybrid − BM25 |12.95 [10.45, 15.40]|5.06 [3.56, 6.59]|428 / 318 / 348|
| Hybrid − Dense |−6.29 [−8.94, −3.63]|−2.39 [−3.96, −0.75]|388 / 285 / 421|
| H+R − Hybrid |11.26 [8.76, 13.91]|3.78 [2.15, 5.40]|468 / 270 / 356|
| D+R* − Dense |5.05 [2.63, 7.51]|1.55 [0.09, 3.04]|434 / 288 / 372|
| D+R* − H+R |0.08 [−1.06, 1.20]|0.15 [−0.69, 1.05]|247 / 610 / 237|

![Figure 3. Confidence intervals. Exploratory contrasts below the divider](phase7/intervals.png)

For H+R versus Hybrid, supplied recall rose on 226 questions. Of these, 159
improved in F1, 29 tied and 38 regressed. Mean F1 change was +23.99 points
when coverage increased, −0.06 on the 790 ties and −15.83 on the 78 decreases.
Even at unchanged coverage, 284 answers improved and 271 regressed. Equal
recall permits different source order, distractors and visible text. These
descriptive strata do not isolate the effect of any one factor.

## Evidence availability and abstention

Maximum recall measures the best fraction of an eligible annotator's evidence
set matched by the top five parents. Supplied recall repeats this calculation
using only parents visible in full after the 300-token cap per source.
None means zero matches, partial means strictly between zero and one, and full
requires at least one complete set. The two stages regroup the same outputs.

| Stage | Coverage | Outputs | F1 | Abstention |
|---|---|---:|---:|---:|
| Retrieved | None |1687|16.66|24.96|
| Retrieved | Partial |779|30.67|8.60|
| Retrieved | Full |3004|46.87|1.70|
| Supplied | None |1801|18.59|23.49|
| Supplied | Partial |789|30.63|8.49|
| Supplied | Full |2880|46.93|1.70|

![Figure 4. Pooled outcomes by evidence coverage](phase7/coverage.png)

Every method showed higher F1 with complete supplied coverage than without it
(46.11–47.53 versus 19.10–25.09). Coverage and difficulty may covary.
An unannotated passage can support an answer, and a clipped paragraph can
retain the decisive phrase. The difference between stage averages cannot
establish the effect of truncation.

## Error analysis

The flags below overlap. Counts refer to method–question observations and use
objective endpoint scores or recorded LLM decisions. A failed lexical match
alone cannot establish semantic error. Examples are illustrative saved outputs
identified by question ID prefix. No human adjudication was performed.

| Diagnostic | Count | Example and interpretation |
|---|---:|---|
| No annotated parent retrieved |1,687|Hybrid, 8cf52ba480. Asked for baselines, it abstained. Both references name ESIM.|
| Partial retrieval |779|BM25, c7f43c95db. Half the evidence matched. “Yes [S1] [S5]” matched all three skip-gram references.|
| Answered, zero F1 despite full supplied coverage |89|Hybrid, cc8bcea405. Asked whether each image had one caption, it answered No against two Yes references. Six cases met the narrower opposite-polarity screen below.|
| LLM-grounded with zero F1 |288|H+R, c2497552cf. The judge accepted “200 videos [S2]” against references 177 and 1,268. This discrepancy cannot be resolved from overlap alone.|
| F1 of one, LLM-unsupported |49|D+R*, 8599d6d14a. A No answer about mBERT fine-tuning matched one conflicting vote. The judge found insufficient support. Fifteen of 49 involved conflicting votes.|
| Absent or invalid source markers on answers |28|Validity below one among 4,931 answers. This syntax check does not establish support.|
| LLM citation correctness below validity |278|BM25, c7f43c95db. Both citations were valid IDs, but the judge credited only one.|
| Coverage reduced by clipping |138|H+R, 2abcff4fde. Coverage dropped from full to zero and the model abstained on open sourcing. The lost text's effect is unknown.|
| Abstention |539|421 followed zero retrieved matches, while 49 occurred with full supplied coverage.|

The narrow Boolean screen requires full supplied coverage, unanimous Boolean
references, zero F1 and a Yes or No prefix before the citation. The lexical
and LLM disagreement screens use exact F1 endpoints among 4,820 valid judgments.
Across 27,350 paragraph occurrences, 1,065 were clipped. Of 138 coverage losses,
124 removed full-set status. Only two losses coincided with abstention.
These diagnostics are post hoc and cannot attribute individual failures to a
specific component.

## Missing judgments and LLM reliability

111 of 4,931 answers (2.25%) exhausted the judge retry limit. Final checks
rejected 98 source-ID lists, ten inconsistent evidence bases and three
inconsistent reasons. For example, Dense on 97055ab022 matched both Yes
references about human evaluation but has no valid support judgment.
Unresolved cases averaged 45.47 F1 and 40.22 output tokens versus 38.95 and
48.09 among judged cases. Missingness may be selective.

| Method | Failed / answered | Grounded all | Grounded answered | Citation correct all | Citation correct answered |
|---|---:|---:|---:|---:|---:|
| BM25 |18 / 900|76.69–78.34|93.22–95.22|76.08–77.45|92.48–94.14|
| Dense |25 / 995|85.10–87.39|93.57–96.08|84.65–86.39|93.07–94.98|
| Hybrid |23 / 976|83.18–85.28|93.24–95.59|82.50–84.29|92.47–94.48|
| H+R |21 / 1029|88.67–90.59|94.27–96.31|88.08–89.82|93.64–95.49|
| D+R* |24 / 1031|87.84–90.04|93.21–95.54|87.29–88.66|92.62–94.08|

These are missing-assessment bounds. Unresolved grounding contributes zero
to one and unresolved citation correctness zero to the valid-marker fraction.
Abstentions contribute zero only to unconditional scores. The bounds do not
measure judge error. The validation judge accepted a proposed dataset use as
completed work. No human audit was conducted due to time constraints, so
semantic support and citation correctness remain exclusively LLM-assessed.

## Answer formats

Groups use all reference annotations. Mixed includes 363 extractive/free-form,
22 free-form/Boolean and seven extractive/Boolean questions. Format describes
the references, not question semantics. These descriptive subdivisions were
not prespecified for inference.

![Figure 5. F1 by reference format and method](phase7/types.png)

H+R gained 11.39 F1 points over BM25 on extractive questions and 10.34 on
mixed questions. On 142 Boolean-only questions H+R scored 22.74 versus 23.50
for BM25 despite higher recall. Token F1 on a generated response is distinct
from a binary classifier's accuracy. The 66 free-form cases span only
25.70–28.17 F1 across strategies. Small groups, conflicting votes and lexical
penalties for paraphrases limit interpretation.

## Quality and latency

![Figure 6. Mean retrieval latency on a logarithmic scale](phase7/latency.png)

BM25 minimizes retrieval time. Dense slightly outperformed Hybrid on measured
speed and exceeded it on both quality metrics. H+R cost another 245 ms over
Dense for 4.97 recall points and 1.39 F1 points. This latter contrast is
descriptive. Generation alone averaged 1.41–1.51 seconds, so the 13.7-fold
retrieval slowdown is specific to that stage. Retrieval and generation were
timed separately. No end-to-end latency was measured in this analysis.

## Supplementary Dense + reranking

The post hoc condition preserved Dense's 90.84 Recall@20. Its 5.05-point
Recall@5 gain translated into 1.55 additional F1 points versus Dense. Against
H+R, 1,035 questions tied on supplied coverage, but only 610 tied on F1.
Both intervals against H+R span zero. The evidence establishes neither
superiority nor equivalence. Its 278.043 ms estimate adds separately measured
stages and is less directly comparable than the primary timings.

## Conclusion and reproduction

For these eligible within-paper questions and fixed models, H+R produced the
best primary aggregate quality. Dense offered a lower-latency alternative.
Complete evidence was associated with better answers, yet even the full-coverage
group averaged below 47 F1. The results do not establish performance on
unanswerable questions, cross-paper retrieval or other generators.

Run `MPLCONFIGDIR=/tmp/qasper-mpl python3 -B src/evaluation/qasper_analysis.py`
from the repository root with the local prepared test questions, saved rankings,
generation records and summaries. The script uses pandas, NumPy and Matplotlib.
It checks input hashes, top-five alignment, paired coverage, archived deltas and
all 20 missing-judgment bounds. It reads no credentials and makes no requests.

The [figure directory](phase7/) contains 450 dpi PNGs and vector PDFs with
matching stems. Figures 1, 2 and 6 use [method means](phase7/methods.csv).
Figures 3–5 use [intervals](phase7/intervals.csv), [coverage](phase7/coverage.csv)
and [formats](phase7/types.csv). Additional tables give [changes](phase7/changes.csv),
[errors](phase7/errors.csv), [diagnostics](phase7/diagnostics.csv),
[judge status](phase7/judge_status.csv) and [bounds](phase7/bounds.csv).
CSV scores are proportions. Method means for semantic scores omit missing
values. Use the bounds file for full denominators.
