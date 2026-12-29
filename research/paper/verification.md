# Numerical consistency and citation review

The original manuscript is commit `08efd56` and the integrated results are
`adf5eaf`. No retrieval, generation or judging was repeated. Only the new
H+R minus Dense contrast used new bootstrap computations.

## Numerical review

| Item | Evidence and outcome |
|---|---|
| Selection | [Preparation](../qasper/preparation.json) gives 1,451 − 79 − 164 − 114 = 1,094. Across 393 eligible papers, 1,094 × 5 = 5,470 outputs. |
| Methods | [Phase 5](../qasper/phase5.md), [retrieval freeze](../qasper/phase5_freeze.json) and [generation freeze](../qasper/phase6_frozen.json) establish parent aggregation, top 20, fusion constant 60, five parents, 300-token caps and fixed generation settings. |
| Primary estimates | [Method means](../qasper/phase7/methods.csv) and [retrieval report](../qasper/phase5_test.md) agree with Table 2. Mean-ref R5 is the sensitivity variant. Generation sensitivity follows [Phase 6](../qasper/phase6_test.md). |
| Intervals | [Paired contrasts](../qasper/phase7/intervals.csv) supply both endpoints and estimates for six contrasts on two metrics. First four primary, last two exploratory. Values use unrounded differences before display rounding. |
| Support | [Bounds](../qasper/phase7/bounds.csv) provide 20 ranges, including the corrected D+R unconditional citation correctness upper bound of 88.66%. The 111 failures stay in full denominators. These ranges do not quantify judge accuracy. |
| Diagnostic examples | [Integrated report](../qasper/phase7_analysis.md) identifies the original ESIM, skip-gram, open-source, caption, video and mBERT cases. These are illustrative. There was no human validation. |
| Figures | Four plotted PDFs are byte-identical to their [Phase 7 originals](../qasper/phase7/). Figures 1 and 5 replot saved means and depth-specific recall. The exploratory condition appears in the original plots and has its own results subsection. |

The included Python check confirms selected formatted values occur in both
versions, checks bibliography keys and URLs, compares figure bytes and verifies
selection arithmetic. It does not establish the meaning or placement of a
number. Tables and surrounding interpretations were also reviewed against the
reports. The final Tectonic build includes BibTeX. Rendered pages were inspected
for breaks, clipping and readable tables. This review is editorial and numerical.

## Academic references

Numbers follow first appearance. The bibliography records the specific
versions consulted. Model names and parameter values document local
configurations. Literature citations describe methods and dataset context.

| No. | Record checked | Use |
|---|---|---|
| 1 | [Lewis et al., NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html) | RAG framework |
| 2 | [Dasigi et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.365/) | QASPER task and evidence annotations |
| 3 | [Robertson and Zaragoza, 2009](https://doi.org/10.1561/1500000019) | BM25 background |
| 4 | [Karpukhin et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.550/) | Dense retrieval concept, not a claim to use DPR weights |
| 5 | [Cormack, Clarke and Büttcher, SIGIR 2009](https://dblp.org/rec/conf/sigir/CormackCB09.html) and [SIGIR record](https://ir.webis.de/anthology/publications/rec%2Bconf%2Bsigir%2BCormackCB09) | Reciprocal rank fusion |
| 6 | [Nogueira and Cho, 2019](https://arxiv.org/abs/1901.04085) | Joint passage reranking, cited as arXiv |
| 7 | [Gao et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.398/) | Evaluating citations separately from answer quality |
| 8 | [Thakur et al., 2021](https://arxiv.org/abs/2104.08663) | BEIR benchmark |
| 9 | [Liu et al., TACL 2024](https://aclanthology.org/2024.tacl-1.9/) | Context placement |
| 10 | [Zheng et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html) | Judge limitations |
| 11 | [Xiao et al., 2023](https://arxiv.org/abs/2309.07597) | C-Pack and BGE family |
| 12 | [Wang et al., 2020](https://arxiv.org/abs/2002.10957) | MiniLM architecture |

**Flag for external verification if pagination is required.** For reference 3,
the [publisher listing](https://www.emerald.com/ftinr/article-abstract/4/1-2/1/1326508/The-Probabilistic-Relevance-Framework-BM25-and)
displays 4(1–2), 1–174, while the [original article citation](https://scispace.com/pdf/the-probabilistic-relevance-framework-290mics7xy.pdf#page=3)
reports 3(4), 333–389. The manuscript omits volume, issue and pages for this entry.
The online bibliography link uses the verified DOI. No placeholder citations are used.

## Local release audit

* `supplement.py` verified frozen hashes before reading the held-out question,
  ranking and generation files. `check_saved.py` separately reconstructed the
  107-question polarity panel from saved references and an alternative first-word
  parser, checked citation markers against supplied IDs and matched all rates.
  The first-word implementation is a cross-check on these outputs, not a
  substitute for the published regex on new data.
* For H+R minus Dense, the first implementation resampled sums and sizes by
  indexing. The second constructed a paper multiplicity matrix and multiplied
  it by cluster totals. Both produced the same two point estimates and four
  endpoints within floating-point tolerance. F1 was 1.3929 points
  [−0.0586, 2.8513] and Recall@5 was 4.9699 [2.4642, 7.5788].
* Recomputed means, medians and p95 from the archived time arrays. Matched
  all 25 points of the depth plot, the 30 coverage groups and all three
  H+R versus Hybrid change rows. Verified six qualifying Boolean reversals
  on four distinct questions. Checked the current CPU and RAM separately
  from historical metadata. Both local model weight hashes matched the
  recorded SHA-256 values. Provider and client timestamps agreed on the UTC date.
* SHA-256 manifests before and after the revision matched for 16,899 files
  under data/qasper, excluding cache, pilot-deps and Python bytecode directories.
  No differences in src, tests or research/qasper relative to 08efd56.
* The four test discovery runs below passed 12, 5, 3 and 3 tests respectively,
  with the offline flag enabled. These are artifact, protocol and fixture tests.
  No retrieval, generation or paid request was made.
* Tectonic compiled 15 single-column pages with no unresolved citations or box
  warnings. Poppler renders were inspected for spacing, labels, tables and page
  breaks. `check_pdf.py` checked decimal values, declarations, seven table and
  six figure captions, twelve reference numbers, both Wen-tau spellings and all
  twelve PDF URL targets against BibTeX. Source records were checked separately.
  The RRF DOI endpoint did not resolve through the inspection tool, so the
  manuscript links directly to the verified DBLP record. The BM25 pagination
  discrepancy above remains intentionally excluded.

From the repository root with the original cached files available, run

```sh
for pattern in 'test_qasper_generation*.py' test_qasper_protocol.py test_qasper_heldout.py test_qasper_supplement.py
do
  HF_HUB_OFFLINE=1 python3 -B -m unittest discover -s tests -p "$pattern" || exit 1
done
cd research/paper
python3 verify.py
python3 check_saved.py
python3 check_pdf.py
```

The PDF audit requires pypdf. The archived data audit requires pandas and NumPy.
Review of automated outputs is not human validation of answer support.
