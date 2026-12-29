# QASPER preparation report

The [machine-readable report](preparation.json) contains pinned source and tokenizer revisions,
split counts, training examples with annotation IDs and evidence locations, validation status
and SHA-256 hashes of all six files. Examples show individual evidence items. A question's
eligibility can come from another annotation.

## Reproduction

From the repository root use Python 3.12.1 with the tested packages below.
The first run needs access to Hugging Face for three official QASPER Parquet files
and the BGE small English v1.5 tokenizer JSON. No model weights are needed.

```sh
python3 -m pip install datasets==5.0.1 huggingface-hub==1.27.0 tokenizers==0.22.2
python3 src/evaluation/prepare_qasper.py
python3 -m unittest discover -s tests -p 'test_prepare_qasper.py' -v
```

With the pinned files cached, prefix the last two commands with `HF_HUB_OFFLINE=1`.
Preparation overwrites the six generated files and report. Use Git to compare the
regenerated report against the committed version. The integration test requires the prepared files.

## Results

| Split | Papers | Paragraphs | Zero tokens | Over 510 | Questions | Primary | Mixed | Unanswerable | Answerable without complete evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 888 | 47,687 | 805 | 109 | 2,593 | 1,849 | 7 | 271 | 466 |
| Validation | 281 | 13,594 | 328 | 22 | 1,005 | 745 | 75 | 60 | 125 |
| Test | 416 | 20,221 | 404 | 33 | 1,451 | 1,094 | 164 | 79 | 114 |
| Total | 1,585 | 81,502 | 1,537 | 164 | 5,049 | 3,688 | 246 | 410 | 705 |

All 7,993 annotations and 12,761 evidence occurrences are retained. Of the latter,
11,137 resolve to a unique paragraph (427 via whitespace normalization), 28 have
alternative locations, 498 are headings, 963 tables and 135 figures. Zero remain
unclassified. Category counts measure occurrences, including repeats across annotators.

## Output contract

The ignored directory `data/qasper/prepared/` holds UTF-8 JSONL for train, validation and test.

- `<split>.paragraphs.jsonl` stores the paper ID, original section name and text,
  zero-based section and paragraph indices, and ID `{paper_id}_{section_index}_{paragraph_index}`.
  Content tokens exclude special tokens, padding and truncation. Filter by `indexable`
  before future indexing. Keep `needs_split` rows intact until the later splitting stage.
- `<split>.questions.jsonl` stores the original question and ID, paper ID, split,
  answerability, eligibility reason and primary flag. Ordered annotations retain the full
  raw answer (including highlighted evidence), worker and annotation IDs, typed reference
  and ordered evidence mappings. Boolean false means No. Each mapping retains text,
  category, method, alternative paragraph IDs and usability. Alternatives represent
  one unresolved evidence item. They are never counted as separate required passages.

The mapper recognizes explicit float markers, checks exact body text and exact section
headings, then collapses whitespace for remaining body matches. It preserves case,
punctuation and original text. Body locations are restricted to the question's paper.
Only the original evidence list determines completeness. An answerable annotation must
have at least one item and every item must resolve uniquely to an indexable paragraph.
A question needs one such annotation and no unanswerable votes. Keep only complete
annotations of primary-eligible questions for future primary relevance judgments.
The policy leaves annotation aggregation for the evaluation design phase.

## Validation

Five tests passed, including a full read-back against the pinned source. Checks cover
global ID uniqueness, disjoint papers, original positions and text, all raw answers,
Boolean values, evidence locations, token boundaries and eligibility. The 1,361
excluded questions remain available for separate analysis. Primary results will
describe the text-evidence subset and cannot establish performance on visual evidence
or abstention. No retrieval was performed.

## Phase 4 — offline indexing pilot

[Measured run and dependencies](indexing.json) · [Implementation](../../src/evaluation/index_qasper.py) · [Tests](../../tests/test_index_qasper.py)

The first 20 papers in prepared training order contained 1,622 original paragraphs.
169 zero-token entries were skipped. Of 1,453 indexable parents, 1,450 remained
intact and three became seven windows, yielding **1,457 shared rows** and 111,555
content tokens including overlap. No validation or test indexes were built.

### Reproduction

Use Python 3.12.1, the Phase 3 prepared training file and report, and the complete
cached model snapshot listed in indexing.json. In a dedicated environment with
these dependencies installed, run from the repository root:

```sh
python3 -m pip install torch==2.13.0 transformers==5.15.0 numpy==2.4.6 tokenizers==0.22.2 huggingface-hub==1.27.0 rank-bm25==0.2.2
HF_HUB_OFFLINE=1 python3 src/evaluation/index_qasper.py --batch-size 16
HF_HUB_OFFLINE=1 python3 -m unittest discover -s tests -p 'test_index_qasper.py' -v
```

The measured run used system Python and exposed just the existing virtual environment's
rank_bm25 module and distribution metadata via local symlinks. On this machine prefix
the two offline commands with `PYTHONPATH=data/qasper/pilot-deps` to use that setup.
No package installation or model download was needed. The virtual environment's own
PyTorch import stalled. Device preference is CUDA, MPS, CPU. The run used CPU.

The command is limited to 20 training papers. A fresh run writes timing data to
`data/qasper/index/pilot-run.json` so reruns leave the checked-in pilot report intact.
A partial or cached rerun prints its own elapsed time. Completed paper shards survive
interruption. A missing manifest, changed configuration, changed units or invalid file
hash forces a rebuild of the affected shard. Use one writer. Batch size affects execution,
not cache identity. Use a separate clean checkout to time a fresh build.

### Index contract and fairness

Only original paragraph text enters either index. The input paragraph file is checked
against the Phase 3 SHA-256. Neither question files nor evidence labels are read.
Use `load_paper(OUT, split, paper_id)` with the question's associated key to obtain
ordered units, dense matrix and BM25 scorer. There is no global candidate pool.
Files under `data/qasper/index/<split>/<paper_id>/` are ignored by Git.

- `units.json` maps local row numbers to child IDs (`paragraph_id:token_start`),
  parent paragraph IDs, original section metadata, body text spans and token IDs.
  Offsets are zero-based, end-exclusive. The inherited content_tokens and needs_split
  describe the parent. Unit length equals token_end minus token_start.
- Up to 510 content tokens stay intact. Longer parents use 400 tokens with 80 overlap,
  stopping at the first window reaching the end. Original tokenizer offsets select
  raw sparse text. Dense inputs slice the original token sequence directly, avoiding
  decode/retokenize drift. A boundary can divide a word, so sparse terms at the edge
  may be fragments. Tests reconstruct both raw text and token IDs without gaps.
- `dense.npy` contains 384-dimensional float32 vectors. The pinned BGE model uses
  unprefixed passages, CLS pooling, L2 normalization and masked padding. For later
  short search queries prepend `Represent this sentence for searching relevant passages: `
  including the trailing space, as specified in the cached model card. No queries were
  encoded. Normalized dot product supports cosine ranking.
- `bm25.json` stores rank-bm25 0.2.2 BM25Okapi state per paper, including document
  frequencies by row, lengths and IDF. Production uses the same algorithm and builds
  from database rows on demand. Here lowercase text, repair spaced decimals, remove
  whitespace around hyphens and split on whitespace. Use the same terms function for
  future questions. No stemming or stopword removal. k1=1.5, b=0.75, epsilon=0.25.
  Negative IDFs receive epsilon times mean IDF. The serialized state is version-specific.
- `manifest.json` binds ordered chunk IDs, configuration and checksums. Aggregate child
  results by paragraph_id before future paragraph scoring. The score aggregation and
  tie-breaking rules still need to be specified before evaluation.

### Measurements and validation

The first build took 15.79 s including 3.73 s for model setup and 11.39 s inside
batched encoding. Peak process RSS was 1.135 GiB (macOS getrusage, including imports
and weights). The 80 shard files used 5,447,096 logical bytes (5.19 MiB), excluding
model, dataset, cache and filesystem allocation overhead. Five tests passed. They
check boundary cases, reconstruction, deterministic IDs, paper isolation, sparse
statistics, dense values and shape, row agreement, reuse and corruption recovery.
The second run reused 20/20 shards in 0.45 s without loading model weights into an encoder.

Scaling non-setup time by 79,965 / 1,453 parents and adding setup once gives 667 s
(11.1 min). One paper contributed 526 units, and the pilot averaged only 76.8 tokens
per parent including overlap. Using Phase 2 rounded split means (102.07, 103.24, 100.41)
times their paragraph counts as a full token proxy gives about 901 s (15.0 min).
This second projection omits future overlap in the numerator. Neither estimate accounts
fully for padding, attention cost, device load or per-paper overhead. These are planning
estimates, not a confidence interval. No retrieval quality measurements were made.

## Phase 4 — full corpus

Use [the full build](../../src/evaluation/index_qasper_full.py) followed by
[the finalizer and validator](../../src/evaluation/validate_qasper_index.py).
The pilot command above retains its 20-paper limit. The full command checks the
pilot package versions, model revision, weights hash, device and configuration.
It processes the prepared paragraph files in split order. Existing valid pilot
shards are reused. The finalizer checks each official roster from the cached,
pinned Parquet files (only id and full_text columns). It creates empty shards
only for verified zero-body papers. Both commands must complete before use.

### Offline reproduction

Use the pilot packages above plus pyarrow 24.0.0. Keep the pinned Parquet files
and model snapshot in the Hugging Face cache. Use one writer at a time.

```sh
HF_HUB_OFFLINE=1 python3 src/evaluation/index_qasper_full.py
HF_HUB_OFFLINE=1 python3 src/evaluation/validate_qasper_index.py --finalize
HF_HUB_OFFLINE=1 python3 -m unittest discover -s tests -p 'test_index_qasper.py' -v
```

On this Mac, prefix each command with `PYTHONPATH=data/qasper/pilot-deps` as in
the pilot. The ignored symlinks expose only rank_bm25.py and its dist-info from
the project virtual environment to system Python 3.12.1. In a clean environment
install the pinned packages together and omit that prefix. All measurements
used the CPU, float32 and batch size 16. PyArrow may warn about blocked macOS
CPU-cache sysctl queries under the sandbox. No source data is fetched remotely.

Rerun validation without `--finalize` to verify existing shards without writing
any shard. Local run receipts are `full-build.json`, `full-resume.json` (a
cache-only build) and `audit.json` in the ignored index root. A build receipt
measures one invocation. An interrupted run can resume from completed papers.
The setup and inference timers are subsets of the build time. The validator's
time includes roster checks, empty shard finalization and rereading the entire
index. RSS is the process high-water mark, not cumulative allocation. Storage
counts logical bytes in the four shard files per paper, excluding receipts,
filesystem overhead, inputs, Python packages and the cached model.

### Coverage and integrity

Training paper `1801.07804` has no body sections in the pinned Parquet file.
It has no corresponding paragraph JSONL lines. Its explicit zero-candidate
shard has an empty unit list, a (0, 384) float32 matrix, and a BM25 status
marker. The loader returns None for its scorer. A caller must handle this case
without searching another paper. No titles, abstracts or artificial text were
inserted. This is separate from the 1,537 zero-token paragraph records.

Validation checks file digests, exact regenerated unit records, the global
uniqueness of chunk IDs, paper membership, disjoint official splits, and
reconstruction of both raw text and token IDs. Every vector must be finite,
384-dimensional and within 1e-5 of unit norm. Row alignment relies on ordered
chunk IDs, source metadata and the checksummed dense matrix written together.
It does not independently re-encode every passage. The manifest tree digest
hashes sorted paper manifest hashes with their split and paper keys in Phase 3
split order. It identifies this build. Floating-point outputs can vary across
hardware, package versions and batch settings.

For every nonempty paper the validator rebuilds BM25 from the shared units,
compares all serialized scorer fields and requires bit-for-bit equal finite
score arrays for four probes (first sorted term, repeated and mixed terms,
an out-of-vocabulary term and a maximum-IDF term). These checks test storage
fidelity, without question text, ranking, gold labels or retrieval metrics.
BM25 statistics are local to each paper. Negative IDF flooring on small corpora,
punctuation attached to words and split-word fragments can affect lexical
scores. Overlap repeats some tokens and gives longer paragraphs more candidate
windows. How to combine child scores and break ties remains open. The indexes
cover body text only, with no separately indexed headings, figures or tables.
The pilot query prefix is documented for later use. No queries were embedded
and no evaluation parameters were selected using the held-out splits.

### Final measured results

The [persistent JSON report](indexing.json) preserves the pilot at the top level.
Use its `full_corpus` field for the final configuration, source hashes, split
times, validation, manifest tree digest, storage and resume results.

| Split | Papers | Nonempty indexes | Original paragraphs | Indexable parents | Oversized | Shared rows | BM25 probes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 888 | 887 | 47,687 | 46,882 | 109 | 47,036 | 3,548 |
| Validation | 281 | 281 | 13,594 | 13,266 | 22 | 13,298 | 1,124 |
| Test | 416 | 416 | 20,221 | 19,817 | 33 | 19,869 | 1,664 |
| Total | 1,585 | 1,584 | 81,502 | 79,965 | 164 | 80,203 | 6,336 |

The 164 oversized parents yielded 402 windows. All rows together contained
8,320,063 content tokens including overlap. The build reused 20 pilot papers
(1,457 vectors) and encoded 78,746 new vectors for 1,564 additional papers.
No paper appeared in more than one split. Every score array matched exactly.
The largest absolute deviation from unit norm was 2.3842e-7.

Build time was 879.93 s, including 853.92 s in batched encoding. Finalization
and full validation took 25.54 s, for 905.47 s combined. This excludes the
prior pilot, development checks and subsequent cache-only run. Peak process
RSS was 1,174,487,040 bytes (1.094 GiB) for indexing and 166,084,608 bytes
for validation. The 6,340 files used 352,276,621 logical bytes (335.96 MiB).
A separate cache-only run reused all 1,584 nonempty indexes in 12.38 s with
zero inference. All eight indexing tests passed.

## Phase 5 — validation retrieval

See the [validation report](phase5.md) for all metrics, paired intervals, limitations and reproduction commands. Test evaluation remains pending.

## Phase 5 — held-out retrieval

See the [final comparison](phase5_test.md) and [pre-test freeze](phase5_freeze.json). The split-aware runner now protects existing output directories. The validation report describes the earlier validation-only revision.

## Phase 6 — generation validation pilot

See the [development report](phase6_pilot.md) for the matched 20-question pilot, judge rubric, costs and limitations. No generation test run has been performed.

[Phase 6 proposed protocol and validation verification](phase6_refinement.md)

[Phase 6 held-out generation, support metrics and limitations](phase6_test.md)
