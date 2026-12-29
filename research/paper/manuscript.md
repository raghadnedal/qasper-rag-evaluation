# Comparative Evaluation of Retrieval Strategies in Retrieval-Augmented Generation for Scientific Question Answering

**Raghad Abed**

Independent Researcher and Undergraduate Computer Engineering Student, Islamic University of Gaza, Palestine.

Independent research manuscript

## Abstract

Does retrieving more annotated evidence help a language model answer questions about a scientific paper? This study evaluates four retrieval strategies on 1,094 answerable QASPER questions with uniquely mapped evidence from 393 papers. Each method searched a known paper and supplied five ranked paragraphs to the same generator. Hybrid rank fusion followed by reranking had the highest primary Recall@5 (68.86%) and maximum-reference token-overlap F1 (38.02%). Compared with fusion alone, reranking increased recall by 11.26 percentage points and token F1 by 3.78 points (95% paired interval 2.15 to 5.40). Dense retrieval took 19.34 ms on average versus 264.65 ms for reranked fusion. Their token F1 difference was uncertain in a post hoc comparison. A separate exploratory experiment reranked dense results. Within each of the five conditions, mean token F1 rose and abstention fell across groups with no, partial and complete annotated evidence visible in full. These associations do not establish causation. Token overlap measures agreement with references. A separate language model assessed evidence support without human validation.

## Introduction

Consider a reader asking whether the authors of a study used a particular dataset. A paragraph describing a possible future application may contain the dataset name and the correct technical terms. A different paragraph may list the data actually used. The first passage can look relevant to a search system while providing weak support for an answer.

Retrieval-augmented generation (RAG) gives a language model access to passages selected at question time [1]. In a research assistant, those passages also give readers a way to check the answer. Measuring only the final answer makes it difficult to tell whether the system found the evidence in the first place. Measuring only retrieval leaves open whether the model made use of what it received.

This study therefore evaluates two stages on the same questions. The first compares ranked paragraphs against annotated evidence. The second uses those saved rankings to generate answers. The study asks two questions.

**RQ1.** Which retrieval strategy places the largest share of annotated evidence in the first five paragraphs of the associated paper?

**RQ2.** With the generator and context limits held fixed, how do retrieval strategies differ in reference token overlap, abstention and language-model assessments of support from the supplied text?

<!-- page -->

## Related Work

The RAG framework studied by Lewis and colleagues combined a retriever with a generative model for knowledge-intensive tasks [1]. Here the retriever and generator remain fixed during evaluation. The experiment varies the selection and ordering of passages while keeping the answering instructions identical.

QASPER provides questions about scientific papers together with answers and supporting evidence [2]. Its annotators can give different valid answers or identify different supporting paragraphs. This matters for evaluation. A method might recover one annotator's entire evidence set while missing another's. The analysis reports how the choice of annotation affects the results.

BM25 ranks text using matches to query terms, accounting for term frequency and document length [3]. Dense passage retrieval represents questions and passages as vectors, which allows related wording to match even when the texts share few terms [4]. Reciprocal rank fusion combines ranked lists without requiring their original scores to share a scale [5]. A further option is to score each question and passage together with a transformer, as in BERT passage reranking [6]. Joint scoring costs more per candidate, which motivates applying it only to a shortlist.

Work on generation with citations distinguishes answer quality from the quality of the references attached to it [7]. A correct answer can cite the wrong paragraph. Conversely, an answer can accurately repeat a supplied passage yet fail to address the question. The two experiments keep these outcomes separate.

The BEIR benchmark found strong average performance from reranking across retrieval tasks, alongside higher computational cost [8]. A within-paper search has a much smaller candidate pool. This study measures that trade-off directly. Liu and colleagues found that the position of information affected performance in long contexts [9]. Here a separate issue arises when a passage is cut before the relevant sentence. Finally, Zheng and colleagues documented biases in automated judgments of chatbot responses [10]. Their setting differs from evidence verification, but it motivates reporting which decisions the judge could not resolve.

The BGE embedding family is described in work on C-Pack [11], and MiniLM uses knowledge distillation to compress transformers [12]. Those papers provide model background. The precise English encoder and passage reranker used here are identified by checkpoint revisions in the reproducibility guide.

<!-- page -->

## Methodology

### Dataset and question selection

The study used the official allenai/qasper Parquet snapshot. It preserved the original paper splits and used structured paragraphs instead of extracting text again from PDFs. The training split contained 888 papers. No model was fine-tuned. Development used 745 eligible questions from the validation split of 281 papers.

The test split contained 1,451 questions from 416 papers. Each question was linked to its paper before search. The evaluation therefore measures a system's ability to locate information within a known document. It does not test whether a system can identify the right paper in a collection.

Table 1. Test question selection. The exclusion groups are mutually exclusive.

| Decision | Questions |
|---|---:|
| All annotations marked unanswerable | 79 |
| Annotators disagreed on answerability | 164 |
| No complete, uniquely mapped body-text evidence set | 114 |
| Included in both experiments | 1,094 |
| Total | 1,451 |

### Evidence mapping and indexing

Each paragraph received an identifier based on the paper, section position and paragraph position. The preparation procedure first looked for an exact evidence match within that paper. If this failed, it compared the texts after normalizing whitespace. It retained multiple possible locations rather than choosing one. Headings, figures, tables, ambiguous matches and unmatched items remained separate from uniquely matched body paragraphs.

An eligible question needed at least one answerable annotation whose entire nonempty evidence set mapped uniquely to nonempty body paragraphs. Annotations stayed separate. For example, if one annotator identified paragraphs A and B and a second identified C alone, a ranking containing C alone could satisfy the second annotation. This rule avoids requiring a system to find the union of alternative explanations.

Of 20,221 test paragraphs, 404 contained no content tokens and were excluded from indexing. The 33 paragraphs exceeding 510 BGE content tokens were split into windows of 400 tokens with an overlap of 80. All other nonempty paragraphs remained intact. Both indexes used the same text. The best scoring window determined its parent paragraph's score. A long paragraph could therefore occupy only one position in the final ranking.

### Scope of the comparison

QASPER includes unanswerable questions and evidence in such forms as figures and tables [2]. The selection in Table 1 removes those questions that lack a complete, unique text mapping, along with all unanswerable and mixed-answerability cases. This changes the distribution of questions and the scoring denominator. The system measures paragraph recall at a fixed depth and gives the generator a restricted context. Its scores cannot be compared directly with official full-split QASPER scores, even when answer normalization is similar.

<!-- page -->

### Four primary retrieval strategies

**Whitespace-tokenized BM25.** Each paper had its own Okapi BM25 index. The same whitespace tokenizer lowercased each query and passage. It removed whitespace after a period only when a digit immediately preceded the period and another digit followed the whitespace. It then removed whitespace on either side of ASCII hyphens and split on whitespace. For example, “41. 8” becomes “41.8” and “self - attention,” becomes “self-attention,” with its comma. Other punctuation remains attached. There is no stemming or stop-word removal. Thus “model?” can miss “model”, and a spaced minus sign can join unrelated terms. This limitation also applies to the sparse input to Hybrid and H+R. The experiment cannot isolate its contribution to the rankings. The term frequency parameter k1 was 1.5, length normalization b was 0.75 and epsilon was 0.25.

**Dense.** BAAI/bge-small-en-v1.5 encoded passages and questions into 384-dimensional vectors. The encoder used its first token representation and normalized each vector to unit length. Only questions received the search instruction. Exact dot products then gave cosine similarities within the paper.

**Hybrid.** Reciprocal rank fusion used the top 20 distinct parents from each of BM25 and Dense. A paragraph at position r received 1/(60 + r) from that list, with ranks starting at one. An absent paragraph received zero. Adding the two contributions rewards high ranks and agreement between lists.

**Hybrid + reranking.** A cross-encoder (ms-marco-MiniLM-L-6-v2) read the question together with each window from the first 20 hybrid parents. The highest model score for each parent determined the new order. Only passage endings could be cut to fit the 512-token pair limit. Ties throughout retrieval favored the earlier section and paragraph.

### Order of experimental decisions

Before held-out retrieval, validation established the four methods above, model settings, parent aggregation, depth, timing protocol, Recall@5 as the primary metric, annotation-mean sensitivity and the four paired contrasts in Table 3. After inspecting test retrieval, a fifth condition applied the same cross-encoder to the saved Dense shortlist. It was motivated by higher Dense recall at rank 20 and remains exploratory.

The retrieval records document validation checks rather than a hyperparameter sweep. Generation pilots led to increasing the output cap from 128 to 256 tokens and refining the judge rubric and consistency checks. Before held-out generation, the study fixed all five input rankings, prompts, model settings, evidence limits, maximum-reference token-overlap F1, scoring rules, Boolean-conflict sensitivity and paired comparisons. The primary contrasts compared Dense with BM25, Hybrid with BM25, Hybrid with Dense, and H+R with Hybrid at both stages. The two comparisons involving reranked Dense were already designated exploratory. The direct H+R versus Dense intervals, parsed Boolean accuracy and answered-only citation validity were added after both experiments. Coverage subgroups and question-level changes are descriptive analyses. These decisions are documented in repository history rather than a formal preregistration.

<!-- page -->

## Experimental Setup

### Retrieval and answer generation

The retrieval configuration was fixed after validation. The retrieval experiment measured Recall@5 for each complete annotation by dividing the number of distinct supporting paragraphs in the first five positions by the size of the annotated set. It used the highest recall for each question and averaged across questions. A sensitivity analysis used the mean across annotations instead. Hit@5 records whether any evidence was found. Recall@20 shows how much evidence was available to the reranker.

The generation experiment reused the first five ranked parents for each method. Each source contained the first 300 BGE content tokens of its original paragraph, or the entire paragraph if shorter. Unused space was not transferred. The prompt labeled sources S1 to S5 in rank order. A window near the end of a long paragraph could win retrieval even though the generator saw only the beginning.

GPT-4.1 Mini through OpenRouter received the question and sources. It was instructed to give a concise answer, cite supporting source IDs and return UNANSWERABLE when evidence was insufficient. It received no reference answers, evidence labels or method identities. The generator and judge used temperature zero and a maximum of 256 output tokens each. Validation pilots preceded the frozen test run. The generator used openai/gpt-4.1-mini and the independent judge used google/gemini-2.5-flash-lite. The judge was instructed to distinguish completed experiments from proposals, background statements and speculation.

### Scoring answers and support

After removing citation markers, scoring lowercased the text, removed punctuation and English articles, and normalized whitespace. Token precision measures the fraction of predicted tokens shared with a reference. Recall measures the fraction of reference tokens recovered. F1 takes their harmonic mean, counting repeated tokens only as often as they occur in both answers. Each answer received its highest F1 across references. Exact match required the same normalized text as at least one reference. Abstentions scored zero on these answerable questions.

Gemini 2.5 Flash Lite assessed whether the sources supported every material claim and whether individual citations supported their associated claims. It received the generated answer, question and sources without gold answers or method labels. Citation validity measures the fraction of distinct markers pointing to supplied IDs. Citation correctness measures the fraction the judge credited. Missing citations scored zero. An answer could be grounded without citing the right source.

### Statistical comparisons

Questions from the same paper share vocabulary and evidence. To preserve this dependence, the paired bootstrap sampled papers with replacement 10,000 times, retaining their questions and the same draws across methods. Each question contributed equally within a draw. The 2.5th and 97.5th percentiles of paired differences gave pointwise 95% intervals. The analyses used seed 20261223 and no adjustment for multiple comparisons.

<!-- page -->

## Results

### Retrieval and answer overlap

Hybrid + reranking (H+R) led the primary comparison on both measures. Dense ranked second, ahead of Hybrid. Table 2 shows that the new ordering produced by the cross-encoder mattered most near the top. H+R and Hybrid had identical Recall@20 because they shared the same candidates.

Table 2. Test scores (%). Mean R5 averages annotation recall. EM is exact match. D+R* is the post hoc Dense condition.

| Method | R@5 | Mean R5 | Hit@5 | R@20 | F1 | EM | Abstain |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 44.66 | 37.49 | 52.74 | 79.51 | 29.18 | 6.67 | 17.73 |
| Dense | 63.89 | 55.24 | 71.85 | 90.84 | 36.63 | 8.78 | 9.05 |
| Hybrid | 57.60 | 49.51 | 66.45 | 89.43 | 34.24 | 7.77 | 10.79 |
| H+R | 68.86 | 60.46 | 77.33 | 89.43 | 38.02 | 8.87 | 5.94 |
| D+R* | 68.94 | 60.58 | 77.42 | 90.84 | 38.17 | 9.05 | 5.76 |

In all figures, + R indicates reranking. The asterisk marks the exploratory Dense + reranking condition, discussed separately below.

![Figure 1. Recall by rank cutoff. Each reranked curve meets its original shortlist at 20.](figures/recall_depth.pdf)

![Figure 2. Answer F1 using the best reference for each question.](figures/answers.pdf)

Averaging over annotations lowered recall for every method while preserving their order. A separate sensitivity analysis removed the 39 questions with both Yes and No votes. Across the remaining 1,055 questions, F1 was 29.27% for BM25, 37.06% for Dense, 34.48% for Hybrid and 38.40% for H+R. The primary ordering again remained unchanged.

<!-- page -->

### Paired effects and question-level changes

Table 3. First method minus second in percentage points, with 95% intervals.

| Primary comparison | Recall@5 difference | Answer F1 difference |
|---|---:|---:|
| Dense minus BM25 | 19.23 [15.72, 22.68] | 7.45 [5.49, 9.39] |
| Hybrid minus BM25 | 12.95 [10.45, 15.40] | 5.06 [3.56, 6.59] |
| Hybrid minus Dense | −6.29 [−8.94, −3.63] | −2.39 [−3.96, −0.75] |
| H+R minus Hybrid | 11.26 [8.76, 13.91] | 3.78 [2.15, 5.40] |

Reranking Hybrid improved F1 on 468 questions, left 270 unchanged and lowered it on 356. The mean gain therefore describes a balance of improvements and regressions. The four primary intervals for each metric exclude zero. The four planned contrasts omitted a direct H+R versus Dense contrast. A post hoc paired analysis found a 4.97-point recall difference (95% interval 2.46 to 7.58) and a 1.39-point F1 difference (−0.06 to 2.85). The latter interval includes zero.

![Figure 3. Original paired intervals. The last two comparisons are exploratory. The new H+R versus Dense contrast is reported in the text.](figures/intervals.pdf)

### Supplementary experiment with Dense + reranking

Dense recovered 90.84% of annotated evidence at rank 20, compared with 89.43% for Hybrid. Applying the same reranker to Dense produced 68.94% Recall@5 and 38.17% F1. Relative to Dense alone, the gains were 5.05 recall points (95% interval 2.63 to 7.51) and 1.55 F1 points (0.09 to 3.04).

Compared with H+R, the estimated differences were 0.08 recall points (−1.06 to 1.20) and 0.15 F1 points (−0.69 to 1.05). Although the aggregate scores were close, Dense + reranking improved F1 on 247 questions and lowered it on 237, with 610 ties. These data establish neither superiority nor equivalence. The 0.09-point lower limit against Dense is close to zero. The post hoc choice and multiple comparisons make this result particularly fragile.

<!-- page -->

### Evidence coverage and assessed support

Retrieved coverage counts a matched parent even if shown only in part. Supplied coverage counts it only if shown in full. This conservative measure can miss a supporting sentence preserved in a shortened paragraph. For H+R, mean coverage fell from 68.86% retrieved to 66.38% supplied. The corresponding supplied values were 42.80% for BM25, 61.74% for Dense, 55.42% for Hybrid and 66.50% for the exploratory condition.

![Figure 4. Token F1 and abstention after grouping the same 5,470 outputs by retrieved or supplied evidence. Full means that one complete annotation was covered.](figures/coverage.pdf)

Across the five methods, the generator received no fully visible matching paragraph in 1,801 cases, partial coverage in 789 and full coverage in 2,880. F1 rose from 18.59% to 30.63% to 46.93% across these groups. Abstention fell from 23.49% to 8.49% to 1.70%. These groups include repeated observations of each question.

A supplementary check found the same ordering within every strategy. For both retrieved and supplied coverage, mean F1 increased from none to partial to full and abstention decreased. The groups contain different questions and differ in size.

Table 4. Token F1 (%) by supplied coverage. Parentheses give the number of questions. Last column gives abstention percentages in the same order.

| Method | None F1 | Partial F1 | Full F1 | Abstention (%) |
|---|---:|---:|---:|---:|
| BM25 | 16.38 (535) | 28.76 (151) | 46.11 (408) | 31.40 / 11.26 / 2.21 |
| Dense | 19.52 (328) | 32.49 (158) | 46.93 (608) | 21.95 / 9.49 / 1.97 |
| Hybrid | 18.44 (388) | 29.19 (164) | 47.08 (542) | 23.71 / 9.76 / 1.85 |
| H+R | 19.10 (275) | 31.28 (159) | 47.53 (660) | 17.45 / 5.03 / 1.36 |
| D+R* | 21.47 (275) | 31.42 (157) | 46.71 (662) | 15.64 / 7.01 / 1.36 |

<!-- page -->

### Unresolved judgments

All generations completed. Of 5,470 outputs, 539 were abstentions. The judge produced structurally valid decisions for 4,820 of 4,931 answers. After three attempts, 111 judgments still failed validation. The final failures involved 98 invalid source lists, ten inconsistent evidence bases and three inconsistent reasons. All answers retained their lexical scores.

Table 5. Valid IDs and LLM-assessed support (%). D+R* is exploratory. Miss counts unresolved judgments. All includes abstentions at zero.

| Method | Miss | Validity, all | Grounded, all | Grounded, answered | Correct citations, all |
|---|---:|---:|---:|---:|---:|
| BM25 | 18 | 81.90 | 76.69–78.34 | 93.22–95.22 | 76.08–77.45 |
| Dense | 25 | 90.31 | 85.10–87.39 | 93.57–96.08 | 84.65–86.39 |
| Hybrid | 23 | 88.73 | 83.18–85.28 | 93.24–95.59 | 82.50–84.29 |
| H+R | 21 | 93.88 | 88.67–90.59 | 94.27–96.31 | 88.08–89.82 |
| D+R* | 24 | 93.42 | 87.84–90.04 | 93.21–95.54 | 87.29–88.66 |

Among answered cases alone, the citation correctness bounds were 92.48–94.14% for BM25, 93.07–94.98% for Dense, 92.47–94.48% for Hybrid, 93.64–95.49% for H+R and 92.62–94.08% for D+R*.

These LLM-assessed ranges assign unresolved cases zero at the lower end. At the upper end, grounding can reach one and citation correctness can reach the fraction of valid markers. These bounds address missing scores only. They do not account for mistakes in accepted judgments and are not confidence intervals.

### Support and abstention

Table 6. Supplementary citation validity (%). Each output contributes its own valid-marker fraction. An abstention contributes zero to the all-output mean.

| Method | Answered | All outputs | Answered only |
|---|---:|---:|---:|
| BM25 | 900 | 81.90 | 99.56 |
| Dense | 995 | 90.31 | 99.30 |
| Hybrid | 976 | 88.73 | 99.45 |
| H+R | 1,029 | 93.88 | 99.81 |
| D+R* | 1,031 | 93.42 | 99.13 |

All-output validity equals the answered fraction times answered-only validity because every abstention scored zero. Much of the gap in validity therefore reflects how often the model answered. A syntactically valid ID says nothing about whether the passage supports the claim.

For RQ2, the lowest possible H+R all-output grounding and citation correctness scores exceed the highest possible Hybrid scores under the missing-data rules. This ordering holds for the recorded outputs even if every unresolved decision favors Hybrid. Among answered outputs, the ranges admit either ordering. Neither calculation tests a population difference. H+R produced a larger share of outputs assessed as supported across all questions, partly because it abstained less often. The judged outputs alone cannot establish semantic correctness.

<!-- page -->

## Discussion

### Why did the ordering matter?

For RQ1, H+R ranked the largest share of annotated evidence in the first five positions among primary methods. For RQ2, it also had the highest observed primary token F1 and the lowest abstention rate. The change from Hybrid to H+R is particularly informative because the two conditions began with the same 20 parents. Reordering those parents changed which passages reached the generator without expanding the search space.

Hybrid alone performed worse than Dense. One possible explanation is that a paragraph containing several query terms can gain a high position in the fused list even if it discusses a different part of the experiment. The study did not independently label such cases. The results establish the performance of this equal-weight fusion rule, leaving other fusion choices open.

On 226 questions, reranking Hybrid increased supplied coverage. F1 improved on 159 of those questions, stayed unchanged on 29 and declined on 38. On the 790 questions with unchanged coverage, 284 improved, 235 tied and 271 regressed. When supplied coverage decreased, 25 improved, six tied and 47 regressed across 78 questions. Mean changes in F1 were +23.99, −0.06 and −15.83 percentage points for increased, unchanged and decreased coverage, respectively. A recall score cannot tell which distractors appeared next to a supporting passage or where a crucial sentence appeared in the prompt.

### Quality and response time

![Figure 5. Mean retrieval time and recall. The exploratory time adds separately timed stages.](figures/time_recall.pdf)

Retrieval used four CPU threads. Timing included query processing, ranking and any reranking, with indexes and models already available. Mean retrieval times were 0.165 ms for BM25, 19.335 ms for Dense, 19.544 ms for Hybrid and 264.649 ms for H+R. The exploratory estimate was 278.043 ms. Median and 95th percentile times in milliseconds were 0.152 and 0.269 for BM25, 18.915 and 23.228 for Dense, 18.952 and 23.097 for Hybrid, 253.867 and 389.125 for H+R, and 259.506 and 464.308 for D+R*. Dense and Hybrid had similar timings.

Compared with Dense, H+R required about 245 ms more retrieval time per question for an observed gain of 1.39 F1 points. Dense may be preferable when retrieval latency matters, particularly given the uncertainty in this post hoc F1 comparison. Mean generation requests took 1.41 to 1.51 seconds across methods. Since the two stages were timed separately, retrieval speed ratios cannot be applied directly to the entire application.

<!-- page -->

## Error Analysis

### Evidence and answer errors

The following examples illustrate measurable disagreements. They were selected after scoring and do not establish how often a particular semantic error occurs.

**Missing or partial evidence.** In 1,687 outputs, none of the retrieved parents matched the annotated evidence. For a question asking which baselines were used, Hybrid abstained while both references named ESIM. Partial retrieval occurred in 779 outputs. In one example, BM25 recovered half of an evidence set but answered a question about skip-gram word2vec correctly. Both cited IDs existed, yet the judge credited only one.

**Truncation.** The generator received shortened text for 1,065 of 27,350 paragraph occurrences. This lowered measured coverage for 138 outputs and removed full coverage for 124. In one case about whether datasets were open sourced, H+R retrieved a complete set but no matching paragraph remained fully visible. The generator abstained. Only two of the 138 coverage losses coincided with abstention, so the example is unusual.

**Errors after retrieval.** Among non-abstaining outputs with full supplied coverage, 89 received zero F1. Six of these outputs across four questions gave the opposite polarity to unanimous Boolean references. For instance, Hybrid answered No when asked whether each image had one caption. Both references said Yes. Other zero scores require more care because two wordings can convey similar information without sharing tokens.

### Reference format and score disagreements

![Figure 6. Mean F1 by reference format. Mixed indicates that annotators used different formats for the same question. Each count refers to distinct questions.](figures/types.pdf)

H+R gained 11.39 F1 points over BM25 on extractive questions. For Boolean-only references, its F1 was 22.74% compared with 23.50% for BM25. The score considers the full generated text after citation removal, so it differs from binary classification accuracy. Only 66 questions had exclusively free-form references. The subgroup comparisons are descriptive.

<!-- page -->

### Supplementary Yes/No accuracy

The 142 Boolean-only questions include 35 with both Yes and No references. The wider sensitivity analysis excluded 39 conflicts because four more questions mixed Boolean and other reference formats. The post hoc accuracy calculation excludes all mixed formats and all conflicting votes. The remaining 107 questions have 71 unanimous Yes and 36 unanimous No labels.

After removing citation markers and trimming surrounding whitespace, the parser accepts only a leading Yes or No followed by a word boundary, ignoring case. It ignores any explanation after that word. Abstentions, opposite labels and unparsed responses count as incorrect. This rule can accept a correct opening word followed by an inconsistent explanation.

Table 7. Post hoc polarity accuracy. Correct Yes and No counts use the two reference classes. The denominator for accuracy is always 107.

| Method | Yes / 71 | No / 36 | Opposite | Abstain | Unparsed | Accuracy (%) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 59 | 15 | 15 | 18 | 0 | 69.16 |
| Dense | 57 | 14 | 18 | 17 | 1 | 66.36 |
| Hybrid | 63 | 11 | 19 | 13 | 1 | 69.16 |
| H+R | 63 | 14 | 18 | 12 | 0 | 71.96 |
| D+R* | 64 | 14 | 19 | 10 | 0 | 72.90 |

Always answering Yes would score 66.36% in this subset. H+R recovered 63 of 71 Yes answers but only 14 of 36 No answers. The lexical scores in Figure 6 use a different population and penalize extra words. These measures answer different questions.

### Disagreements between lexical and support scores

Among judged answers, 288 were assessed as grounded but had zero F1. For a question about the number of videos, the judge accepted “200 videos” while the two references gave 177 and 1,268. These numbers may describe different subsets. The scores alone cannot resolve the discrepancy.

Conversely, 49 answers received perfect F1 despite a negative grounding decision. Fifteen involved conflicting Boolean references. In one case about fine-tuning mBERT for each language, a No answer matched one reference but the judge found that the text did not justify it. Across answered cases, 28 had missing or invalid markers. In 278 judged answers, the fraction of citations credited by the judge was lower than the fraction of valid source IDs. These diagnostic counts can overlap.

<!-- page -->

## Limitations

First, restricting search to a known paper removes the challenge of locating a relevant publication. Requiring a complete text evidence set also excludes questions that depend entirely on figures or tables. The study cannot establish whether abstention works on genuinely unanswerable questions. Even within the eligible subset, alternative supporting passages may be absent from the annotations.

Second, lexical F1 rewards shared wording. Taking the best reference allows useful alternatives but can also reward incompatible answers. Complete evidence coverage may occur more often on easier questions. The association between coverage and F1 therefore cannot be interpreted as a causal effect of adding a paragraph.

Third, no human audit was conducted due to time constraints. During validation, the judge accepted a proposed use of 55,000 discharge summaries as completed work. A structurally consistent explanation can still misread the evidence. Unresolved answers averaged 45.47% F1 compared with 38.95% for judged answers, so the missing cases may differ systematically. The LLM assessments should be treated as estimates of support under this rubric.

Finally, the comparison used one embedding model, one reranker and one generator. It did not measure variation across repeated generations. The confidence intervals reflect sampling across papers under the recorded outputs. They cannot capture changes in provider behavior, hardware or prompts.

## Conclusion

For the eligible QASPER questions, reranking the hybrid shortlist yielded the highest observed primary evidence recall and token F1. Dense retrieval was faster, and the post hoc interval for the F1 difference included zero. The post hoc results leave the choice between the two reranked methods unresolved. The practical lesson is to measure what the generator receives as well as what the retriever finds. A useful next study would compare alternative ways of selecting text from long paragraphs while keeping the retrieved parents fixed.

<!-- page -->

## Reproducibility and Code/Data Availability

The accompanying repository contains the research code under src/evaluation, the retrieval and generation configurations under research/qasper and supplementary tables under research/paper. The accompanying reproducibility guide gives the dataset snapshot, model revisions, exact prompt and judge-schema locations, validation rules, software versions and hardware records.

The run used Python 3.12.1, PyTorch 2.13.0, Transformers 5.15.0, NumPy 2.4.6 and rank-bm25 0.2.2. The dataset revision begins 06806e46, the BGE revision 5c38ec7c and the cross-encoder revision 233902d2. Full identifiers and weight checksums appear in reproducibility.md.

The exact system prompts, user message templates and strict JSON judge schema are stored in the frozen generation configuration under research/qasper. The judge must give a reason code consistent with its decision, cite existing sources for a positive decision or identify an unsupported claim for a negative decision. An invalid response could trigger up to two retries.

The OpenRouter request logs record 23 December 2026 (UTC). OpenAI served the generator and Google AI Studio served the judge. Retrieval used CPU inference in 32-bit precision with four PyTorch threads on macOS arm64. The dataset is available separately as allenai/qasper. The repository includes aggregate results. Local prepared texts, indexes, per-question outputs and request journals are excluded from this release. Reconstructing the post hoc intervals and polarity counts from individual predictions requires those archived records. Regenerating answers through an external service would incur cost and may produce different outputs.

## Declarations

**Funding and computing support.** This research received no external funding or institutional computing support.

**Competing interests.** The author declares no competing interests.

**AI use disclosure.** OpenAI Codex was used to assist with code implementation, debugging, data analysis, and manuscript preparation. AI tools also assisted with literature exploration and methodological discussions. The author directed the research, made the methodological and experimental decisions, and takes responsibility for the final manuscript and its conclusions.

<!-- page -->

## References

1. Lewis, P., et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html). Advances in Neural Information Processing Systems 33.
2. Dasigi, P., Lo, K., Beltagy, I., Cohan, A., Smith, N. A., and Gardner, M. (2021). [A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers](https://aclanthology.org/2021.naacl-main.365/). NAACL-HLT.
3. Robertson, S., and Zaragoza, H. (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). Foundations and Trends in Information Retrieval.
4. Karpukhin, V., et al. (2020). [Dense Passage Retrieval for Open-Domain Question Answering](https://aclanthology.org/2020.emnlp-main.550/). EMNLP.
5. Cormack, G. V., Clarke, C. L. A., and Büttcher, S. (2009). [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://dblp.org/rec/conf/sigir/CormackCB09.html). SIGIR, 758–759.
6. Nogueira, R., and Cho, K. (2019). [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085). arXiv:1901.04085.
7. Gao, T., Yen, H., Yu, J., and Chen, D. (2023). [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/). EMNLP, 6465–6488.
8. Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., and Gurevych, I. (2021). [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663). arXiv:2104.08663.
9. Liu, N. F., et al. (2024). [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/). Transactions of the Association for Computational Linguistics.
10. Zheng, L., et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html). Advances in Neural Information Processing Systems 36.
11. Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., and Nie, J.-Y. (2023). [C-Pack: Packed Resources For General Chinese Embeddings](https://arxiv.org/abs/2309.07597). arXiv:2309.07597.
12. Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., and Zhou, M. (2020). [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957). arXiv:2002.10957.
