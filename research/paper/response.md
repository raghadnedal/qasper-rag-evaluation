# Response to Claude's pre-release review

The review used the original manuscript at `08efd56`. All section and table
numbers below refer to the revised [manuscript](manuscript.md). The revision
uses archived results. It changes no tested system or primary outcome.

## Critical issues

**C1 · BM25 preprocessing.** Confirmed in
[index_qasper.terms](../../src/evaluation/index_qasper.py) and its query call
in [qasper_retrieval.py](../../src/evaluation/qasper_retrieval.py). Section 3.4
now describes the precise normalization and labels this a whitespace-tokenized
baseline. A question mark can prevent an exact term match. Its effect on the
ranking gap is unknown. This limitation extends to Hybrid and H+R. No rerun.

**C2 · Boolean scoring.** Confirmed that the original F1 counts extra tokens
even when the initial polarity matches. Section 7.3 and Table 7 give post hoc
[accuracy](supplement/boolean.csv) under a leading-word rule. Of 142 Boolean-only
questions, 35 had contradictory labels, leaving 107. Four more conflicts belonged
to mixed-format questions. Unparsed and abstaining responses remain in the
denominator. The main score remains maximum-reference token-overlap F1.

**C3 · Citation validity.** The review's inference was confirmed from the distinct
citation markers in the saved answers. Table 6 gives 99.13–99.81% answered-only
validity, versus 81.90–93.88% overall. The latter includes zeros for abstentions.
Neither score checks entailment. See [counts](supplement/citations.csv).

**C4 · Coverage.** The previous display was pooled. Recalculation confirms
increasing mean F1 and decreasing abstention across none, partial and full
coverage for each method at both stages. The abstract now identifies group means.
Table 4 includes group sizes. [All 30 cells](supplement/coverage.csv) agree with
the Phase 7 aggregates. The comparison does not hold question difficulty fixed.

**C5 · Planning.** Section 3.5 lists the four planned contrasts and distinguishes
retrieval validation from generation pilot changes. Dense + reranking followed
the held-out retrieval results. It was included before held-out generation and
remains exploratory. No validation hyperparameter sweep was documented.
[Protocol chronology](reproducibility.md) distinguishes proposal and commit dates.

**C6 · Reproduction materials.** Section 10 and the [guide](reproducibility.md)
identify exact prompts, schema, model hashes, dataset revision, execution
environment, API timing, routing and limitations. The repository already contained
the [request templates](../qasper/phase6_frozen.json), previously absent from the
manuscript. Code, derived tables and independent checks are included. Raw rankings,
answers and request logs remain outside Git. Their redistribution requires a
separate decision. This is a real limit on third-party replication.

## Important improvements

1. **Direct comparison.** The four archived intervals omitted H+R minus Dense.
   Section 5.2 adds [post hoc paired intervals](supplement/posthoc.csv) in points.
   Recall@5 gained 4.97 [2.46, 7.58] and F1 gained 1.39 [−0.06, 2.85].
   Independent resampling by paper multiplicity confirmed both results.
2. **Support in RQ2.** Section 5.6 distinguishes routing a question to an answer
   from support conditional on answering. The missing-score ranges allow either
   ordering among answered H+R and Hybrid cases. Overlap is not a significance test.
3. **Coverage changes.** Confirmed the missing row. On 78 decreases, F1 improved
   25 times, tied six times and fell 47 times. Section 6.1 reports all three
   directions. See the [paired breakdown](supplement/changes.csv).
4. **Table 2.** The exploratory row now includes 9.05% exact match and 5.76%
   abstention (63 of 1,094), visually marked with an asterisk.
5. **Judge scope.** Sections 4, 5 and 8 describe LLM assessment, the absence
   of human validation, the observed proposal-versus-use error and missingness.
   No new human assessment is implied.
6. **Reference disagreement.** The abstract no longer infers contradiction from
   zero overlap. The narrower check confirmed six bare opposite-polarity outputs
   across four questions with complete coverage and unanimous Boolean references.
7. **Statistical limits.** Section 5.3 flags the exploratory D+R versus Dense
   lower F1 limit of 0.09 points and the lack of multiplicity adjustment.
8. **Best result.** The primary claim is limited to the four original methods.
   D+R's slightly higher numerical result does not establish superiority.
9. **Benchmark scope.** Section 3.3 explains eligibility, search space and input
   differences. The [QASPER paper](https://aclanthology.org/2021.naacl-main.365.pdf)
   reports 33.63 for its full-text model with scaffolding. A subtraction from our
   38.02 would not estimate a comparable improvement.

## Optional improvements

* **Literature.** Added BEIR, context position, automated judging and the BGE
  and MiniLM background papers. The specific checkpoints have separate links.
* **Bibliography.** Replaced the RAG preprint with the NeurIPS record and used
  the conference record for Zheng et al. Protected Wen-tau in BibTeX after
  reproducing the lost hyphen in PDF text. All twelve entries link to records.
* **Figures.** Figure 1 now shows recall over five depths. Figure 5 separates
  methods on different rows so similar points remain legible.
* **Latency.** Recomputed [medians and p95](supplement/latency.csv) from saved
  per-question measurements and retained the special timing caveat for D+R.
* **Declarations.** Added the author's supplied name, affiliation, funding,
  computing support, interest declaration and AI-use disclosure. No contact
  address or ORCID was added.
* **Future work.** Alternative text selection for long paragraphs remains
  deferred. No supplementary computation changes the original evidence.
