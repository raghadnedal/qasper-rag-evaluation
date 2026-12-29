"""Finalize empty bodies and audit all offline shards without loading questions."""
import time
START = time.perf_counter()

import argparse
import hashlib
import json
import resource
import sys
from collections import Counter
from itertools import groupby

import numpy as np
import pyarrow
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

if __package__:
    from . import index_qasper as ix
else:
    import index_qasper as ix


def roster(split):
    """Paragraph JSONL cannot represent papers with no body paragraphs."""
    path = hf_hub_download("allenai/qasper", f"qasper/{split}/0000.parquet",
                           revision=ix.PREP["dataset_revision"], repo_type="dataset",
                           local_files_only=True)
    result = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=["id", "full_text"]):
        for p in batch.to_pylist():
            pid = p["id"]
            ix.require(pid not in result, f"duplicate paper {pid}")
            result[pid] = sum(map(len, p["full_text"]["paragraphs"]))
    ix.require(len(result) == ix.PREP["splits"][split]["papers"], split)
    return result


def check_coverage(rows, items, tok):
    groups = iter(groupby(items, key=lambda u: u["paragraph_id"]))
    for row in rows:
        if not row["indexable"]:
            continue
        pid = row["paragraph_id"]
        key, parts = next(groups)
        ix.require(pid == key, pid)
        text, tokens = "", []
        n = row["content_tokens"]
        for j, u in enumerate(parts):
            start = j * 320
            end = n if n <= 510 else min(start + 400, n)
            left, right = u["char_start"], u["char_end"]
            ix.require((u["token_start"], u["token_end"], u["chunk_id"]) ==
                       (start, end, f"{pid}:{start}"), pid)
            ix.require(len(u["token_ids"]) == end-start and left <= len(text) < right, pid)
            ix.require(u["text"] == row["text"][left:right], pid)
            if j:
                ix.require(len(tokens) < n and tokens[-80:] == u["token_ids"][:80], pid)
            text += u["text"][len(text)-left:]
            tokens.extend(u["token_ids"][80 if j else 0:])
        ix.require(text == row["text"] and tokens == tok.encode(text, add_special_tokens=False).ids, pid)
    ix.require(next(groups, None) is None, "extra parent")


def verify_bm25(items, saved):
    fresh = ix.sparse(items)
    vocab = sorted(fresh.idf)
    # Corpus-derived probes, including repeated and unseen terms. No QASPER questions.
    probes = [[vocab[0]], [vocab[len(vocab)//2], vocab[-1], vocab[-1]],
              ["__qasper_absent_term__"], [max(vocab, key=fresh.idf.get)]]
    for probe in probes:
        a, b = saved.get_scores(probe), fresh.get_scores(probe)
        ix.require(np.isfinite(a).all() and np.array_equal(a, b), "BM25 score mismatch")
    ix.require(vars(saved) == vars(fresh), "BM25 state mismatch")
    return len(probes)


def audit(finalize=False):
    _, tok = ix.local_model()
    seen, chunks = set(), set()
    counts, storage, elapsed = {}, Counter(), {}
    empty = []
    worst_error = 0.0
    digest = hashlib.sha256()
    for split, expected in ix.PREP["splits"].items():
        t = time.perf_counter()
        source = roster(split)
        ix.require(seen.isdisjoint(source), "split overlap")
        seen.update(source)
        c = Counter(papers=len(source), empty_papers=0)
        for pid, rows in ix.papers(split):
            ix.require(source.pop(pid) == len(rows), pid)
            items, x, saved = ix.load_paper(ix.OUT, split, pid)
            ix.require(items == ix.units(rows, tok), f"source mismatch {pid}")
            check_coverage(rows, items, tok)
            for u in items:
                key = u["chunk_id"]
                ix.require(key not in chunks, key)
                chunks.add(key)
            err = float(np.max(np.abs(np.linalg.norm(x, axis=1)-1)))
            ix.require(err <= 1e-5, pid)
            worst_error = max(worst_error, err)
            c["bm25_probes"] += verify_bm25(items, saved)
            c["scorers"] += 1
            c["paragraphs"] += len(rows)
            c["empty"] += sum(not r["indexable"] for r in rows)
            c["oversized"] += sum(r["needs_split"] for r in rows)
            c["parents"] += sum(r["indexable"] for r in rows)
            c["units"] += len(items)
            c["tokens_with_overlap"] += sum(len(u["token_ids"]) for u in items)
        for pid, n in source.items():
            ix.require(n == 0, f"missing prepared body {pid}")
            if finalize:
                ix.build(ix.OUT, split, pid, [], None, empty_body=True)
            items, x, bm = ix.load_paper(ix.OUT, split, pid)
            ix.require(not items and x.shape == (0, 384) and bm is None, pid)
            empty.append([split, pid])
            c["empty_papers"] += 1
        for key in ("paragraphs", "empty", "oversized"):
            ix.require(c[key] == expected[key], key)
        dirs = sorted(p for p in (ix.OUT / split).iterdir() if p.is_dir())
        ix.require(len(dirs) == c["papers"] == c["empty_papers"] + c["scorers"], split)
        for folder in dirs:
            digest.update(f"{split}/{folder.name}/{ix.sha(folder / 'manifest.json')}\n".encode())
            for name in ("manifest.json", "units.json", "bm25.json", "dense.npy"):
                storage[name] += (folder / name).stat().st_size
        counts[split] = c
        elapsed[split] = time.perf_counter() - t
        print(split, dict(c), flush=True)
    total = sum(counts.values(), Counter())
    ix.require(len(chunks) == total["units"] and len(seen) == total["papers"], "global counts")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(status="PASS", splits=counts, totals=total, empty_bodies=empty,
                max_abs_norm_error=worst_error, max_abs_bm25_score_difference=0,
                manifest_tree_sha256=digest.hexdigest(), storage_bytes=storage,
                logical_bytes=sum(storage.values()), pyarrow=pyarrow.__version__,
                split_seconds=elapsed, seconds=time.perf_counter()-START,
                peak_rss_bytes=peak if sys.platform == "darwin" else peak*1024)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--finalize", action="store_true", help="Write verified zero-body shards")
    args = parser.parse_args()
    result = audit(args.finalize)
    (ix.OUT / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"], result["totals"])
