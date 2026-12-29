# Comparative Evaluation of Retrieval Strategies in Retrieval-Augmented Generation for Scientific Question Answering

**Raghad Abed**
Independent Researcher and Undergraduate Computer Engineering Student, Islamic University of Gaza, Palestine

[Read the manuscript (PDF)](research/paper/manuscript.pdf) · [Markdown](research/paper/manuscript.md) · [LaTeX](research/paper/manuscript.tex) · [Reproducibility](research/paper/reproducibility.md) · [Citation](CITATION.cff)

Which retrieval method finds the most supporting paragraphs in a scientific paper?
How do the retrieved passages affect answer token overlap, abstention and
LLM-assessed support? This independent study compares four primary strategies
on 1,094 eligible QASPER questions from 393 test papers. A fifth strategy was
added after inspecting retrieval results. All methods use the same generator
and context limits.

## Held-out results

| Within-paper retrieval | Recall@5 | Token-overlap F1 | Abstention | Mean retrieval time |
|---|---:|---:|---:|---:|
| BM25 | 44.66% | 29.18% | 17.73% | 0.165 ms |
| Dense | 63.89% | 36.63% | 9.05% | 19.335 ms |
| Hybrid RRF | 57.60% | 34.24% | 10.79% | 19.544 ms |
| Hybrid + reranking | 68.86% | 38.02% | 5.94% | 264.649 ms |
| Dense + reranking (exploratory) | 68.94% | 38.17% | 5.76% | 278.043 ms |

Reranking Hybrid improved F1 by 3.78 points over Hybrid alone (95% paired
paper-cluster interval 2.15 to 5.40). The post hoc difference against Dense
was 1.39 points (−0.06 to 2.85). The Dense + reranking time sums separately
measured stages. These scores cover a restricted answerable subset and cannot
be compared directly with full QASPER benchmark scores.

![Mean token overlap and abstention by evidence coverage](research/qasper/phase7/coverage.png)

The generator answered from five ranked paragraphs. F1 measures overlap with
reference tokens. An independent language model assessed grounding and citation
support without human validation. Of 4,931 non-abstaining answers, 111 lacked
a valid judgment. The paper reports missing-data bounds.

## Navigate the repository

| Material | Location |
|---|---|
| Paper, BibTeX, figures, build steps | [Manuscript directory](research/paper/README.md) |
| Review responses and numerical checks | [Response](research/paper/response.md) · [Verification](research/paper/verification.md) |
| Dataset preparation and indexing | [Research guide](research/qasper/README.md) |
| Retrieval | [Primary](research/qasper/phase5_test.md) · [Exploratory](research/qasper/phase5_exploratory.md) |
| Generation | [Frozen prompts and schema](research/qasper/phase6_frozen.json) · [Results](research/qasper/phase6_test.md) |
| Error analysis and aggregate data | [Integrated report](research/qasper/phase7_analysis.md) · [Tables](research/qasper/phase7/) · [Supplement](research/paper/supplement/) |
| Experimental code and original tests | [Implementation](src/evaluation/) · [Tests](tests/) |

## Verify without models or API calls

From the repository root with Python 3.12 and Git, run

```sh
python3 -B tools/check_release.py
python3 -B research/paper/verify.py
```

These checks require only the standard library and Git. The PDF is already
compiled. See the [build instructions](research/paper/README.md) for optional
typesetting and PDF checks. Some original tests require private experiment
artifacts. Running the complete historical suite on a fresh clone will not
supply those files.

## Scope and safety

This is a standalone research snapshot. Earlier commit IDs in the reports
refer to the original development repository. The production assistant,
full QASPER texts, prepared questions, indexes, raw rankings, generation caches
and credentials are excluded. The reports include selected research examples.
Individual-output reanalysis requires the original data archive. See
[reproducibility limits](research/paper/reproducibility.md) and
[remaining limitations](research/paper/release_checklist.md).

**Online experiment commands can incur charges and send source text to external
providers.** Review [SECURITY.md](SECURITY.md) before running research code.
The optional requirements file covers table and figure work only.

## Status and rights

Independent research manuscript. No peer review or publication status is claimed.
See the manuscript for the funding, competing-interest and AI-use disclosures.
No reuse license is granted. See [rights and attribution](RIGHTS.md).

Verify the optional release attachment against the repository copy from the
repository root with `shasum -a 256 research/paper/manuscript.pdf`. The checksum
is recorded in [SHA256SUMS](SHA256SUMS).
