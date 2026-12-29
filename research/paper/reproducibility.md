# Reproducibility and availability

This draft uses the research branch through `08efd56`. The evaluation code is under
[../../src/evaluation](../../src/evaluation). No production services are needed to
inspect the paper. The manuscript and code are prepared for review, with no public
repository address or archival DOI claimed.

## Protocol history

* `c6f3e15` recorded validation, including the four contrasts in the retrieval
  bootstrap implementation. `ece1db8` froze that protocol before test retrieval
  at `7b9dbf7`. The [freeze file](../qasper/phase5_freeze.json) specifies the
  primary Recall@5, cutoffs, aggregation, settings and validation hashes. Contrast
  definitions are in the validation code and [report](../qasper/phase5.md).
* `81997d0` added Dense + reranking after inspection of test retrieval and before
  generation validation. The original four methods remain primary throughout.
* The [generation proposal](../qasper/phase6_proposed.json) at `ea60462` predates
  test generation. Its [frozen counterpart](../qasper/phase6_frozen.json)
  differs only in status and was committed with the completed run at `7a6536a`.
  It specifies best-reference token F1, conflict sensitivity, paired contrasts,
  evidence limits, prompt bodies, model settings and hashes. Secondary scoring
  rules are also in the validation implementation. Failure bounds are reporting
  diagnostics. These records are internal protocol history, not preregistration.
* Phase 7 at `adf5eaf` contains descriptive, post hoc subgroup analysis. This
  revision adds supplementary polarity accuracy, answered-only ID validity and
  a post hoc H+R minus Dense contrast. No test outcomes were used to retune models.

## Inputs and environment

| Component | Recorded settings |
|---|---|
| [QASPER](https://huggingface.co/datasets/allenai/qasper/tree/06806e4608976fc2fac0a090ac425d5b2b29caf4) | Parquet revision `06806e4608976fc2fac0a090ac425d5b2b29caf4`, files `qasper/{split}/0000.parquet`. Hashes of derived files in [preparation.json](../qasper/preparation.json). |
| BAAI/bge-small-en-v1.5 | Revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Weights SHA-256 `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad`. Query prefix `Represent this sentence for searching relevant passages: ` including final space. No passage prefix. |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | Revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Weights SHA-256 `821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae`. Raw logits, batch 16, 512 tokens, question preserved. |
| Machine | Recorded macOS 26.6.2 arm64, CPU float32 and four Torch threads for retrieval. Current workstation reports Apple M4 and 16 GiB. Historical manifests do not independently identify the chip or RAM. Remote inference hardware unknown. |
| Local stack | Python 3.12.1, datasets 5.0.1, huggingface-hub 1.27.0, tokenizers 0.22.2, torch 2.13.0, transformers 5.15.0, NumPy 2.4.6, rank-bm25 0.2.2. The original environment exposed rank-bm25 through a project virtual-environment symlink. A normal installation of that version suffices. |
| Revision environment | pandas 3.0.3, Matplotlib 3.11.0, HTTPX 0.28.1 and python-dotenv 1.2.2 available locally. Client versions were not pinned by the run. Tectonic 0.17.0 compiled the PDF. |

Checkpoint documentation is available for [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5)
and [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).
The latter's published card uses L6. The experimental cache and configuration
use L-6. The commit and checksum identify the actual weights.

The original [research guide](../qasper/README.md) covers data preparation and
index construction. The sparse implementation uses Python lower(), then
`re.sub(r"(?<=\d)\.\s+(?=\d)", ".", text)`, then
`re.sub(r"\s*-\s*", "-", text).split()` on the result. Punctuation, including
a trailing question mark, otherwise remains. BM25 uses each paper's own document
frequencies and rank-bm25's negative-IDF handling. The application code is outside
the experimental path.

## Generation and judgment

The validation and held-out logs show 23 December 2026 UTC. The first and last
held-out provider creation times were 17:47:31 and 18:35:03 UTC. These are
archived dates. The execution client did not pin a provider route. All requests used the OpenRouter chat completions endpoint
`https://openrouter.ai/api/v1/chat/completions`. The [frozen JSON](../qasper/phase6_frozen.json)
contains the exact system prompts under generator.messages[0] and judge.messages[0],
user templates at index 1, the seven explanation codes under reason_text and
the complete strict schema under judge.response_format.json_schema.schema.
The saved generator slug was `openai/gpt-4.1-mini`, with catalog identifier
`openai/gpt-4.1-mini-2025-04-14`. The judge slug was
`google/gemini-2.5-flash-lite`. Logged providers were OpenAI and Google AI Studio.
The catalog names do not guarantee identical future weights. Both used temperature
0 and max_tokens 256. No API seed was specified. Four workers, a 60-second client
timeout, at most three attempts per stage, request hashes, separate caches and
in-flight cost reservations were used. The original run cost $2.72083026.
No paid call is needed for this revision.

The generator receives only question and sources, keyed S1 to S5. The judge
additionally receives the raw answer. See [payload and verdict](../../src/evaluation/qasper_protocol.py)
and [original request construction](../../src/evaluation/qasper_generation.py).
A valid judgment must stop normally and contain exactly grounded, reason_code,
basis, unsupported_claim and supported. The supported reason requires true,
nonempty basis and claim zero. A negative reason requires false, empty basis
and an integer claim index from one through the answer word count. Basis IDs
must exist and supported IDs must have been cited and be valid. Each list must
be unique. A rejected bare Boolean answer must identify claim one and have no
supported citations. These structural checks cannot verify entailment.

Citation validity uses distinct source-like bracket markers detected by the
frozen parser. Only exact supplied IDs count as valid. An answer without
detected markers scores zero. The supplementary parser removes the same markers,
strips surrounding whitespace and matches case-insensitive `^(yes|no)\b`.
It excludes conflicting and mixed-format questions. Answered validity includes
answers whose judgments failed. The paired bootstrap uses the original first-seen
paper order separately for each experiment, seed 20261223, 10,000 draws and
question-weighted percentile intervals.

## Reproduction boundaries

The [supplement](supplement/) and [Phase 7 tables](../qasper/phase7/) are aggregate
data. Raw prepared text, paid outputs, logs, caches and per-question rankings are
outside Git. No third-party redistribution rights or access on request are assumed.
The public files support manuscript compilation and aggregate checks. Independent
reconstruction of post hoc estimates from individual cases requires the original
private files at these paths under data/qasper.

* prepared/test.questions.jsonl
* retrieval/test/results.jsonl
* generation/test/results.jsonl

Run `python3 supplement.py` and `python3 check_saved.py` from research/paper with
those files. The first command rewrites only the six supplementary CSVs. The
second independently audits them. Neither command runs a model. Data regeneration
and online evaluation are separate workflows, outside this release check.
