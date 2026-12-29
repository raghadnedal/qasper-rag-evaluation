"""Shared offline QASPER indexing and training pilot. No question files or production imports."""
import time
START = time.perf_counter()

import argparse
import hashlib
import json
import platform
import re
import resource
import sys
from collections import Counter
from importlib.metadata import version
from itertools import groupby, islice
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "research/qasper"
PREP = json.loads((REPORT / "preparation.json").read_text())
OUT = ROOT / "data/qasper/index"
MODEL = "BAAI/bge-small-en-v1.5"
REV = PREP["tokenizer_revision"]
PREFIX = "Represent this sentence for searching relevant passages: "
PARAMS = dict(k1=1.5, b=0.75, epsilon=0.25)
CONFIG = dict(model=MODEL, revision=REV, dimensions=384, dtype="float32",
              pooling="CLS, L2 normalized", query_prefix=PREFIX, passage_prefix="",
              limit=510, window=400, overlap=80, bm25=PARAMS, format_version=1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local_model():
    path = Path(snapshot_download(MODEL, revision=REV, local_files_only=True))
    require(path.name == REV, "unexpected model revision")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return path, tok


def papers(split):
    require(split in PREP["splits"], "unknown split")
    path = ROOT / "data/qasper/prepared" / f"{split}.paragraphs.jsonl"
    require(sha(path) == PREP["validation"]["sha256"][path.name], "prepared data changed")
    with path.open() as f:
        for pid, group in groupby(map(json.loads, f), key=lambda r: r["paper_id"]):
            rows = list(group)
            require(all(r["split"] == split for r in rows), "wrong split")
            yield pid, rows


def units(rows, tok):
    result = []
    for r in rows:
        text = r["text"]
        enc = tok.encode(text, add_special_tokens=False)
        ids, offsets = enc.ids, enc.offsets
        n = len(ids)
        require((n, n > 0, n > 510) == (r["content_tokens"], r["indexable"], r["needs_split"]),
                r["paragraph_id"])
        if not n:
            continue
        start = covered = char_end = 0
        while True:
            end = min(n, start + 400) if n > 510 else n
            left = offsets[start][0] if start else 0
            right = offsets[end][0] if end < n else len(text)
            require(start <= covered and left <= char_end and right > left, "coverage gap")
            require(end - start <= 510 and right >= offsets[end-1][1], "invalid token span")
            result.append(dict(r, row=len(result), chunk_id=f"{r['paragraph_id']}:{start}",
                               token_start=start, token_end=end, char_start=left, char_end=right,
                               text=text[left:right], token_ids=ids[start:end]))
            covered, char_end = end, right
            if end == n:
                break
            start = end - 80
    require(len({u["chunk_id"] for u in result}) == len(result), "duplicate units")
    return result


def terms(text):
    # Same preprocessing as production, without importing the database client.
    text = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", text.lower())
    return re.sub(r"\s*-\s*", "-", text).split()


def sparse(items):
    return BM25Okapi([terms(u["text"]) for u in items], **PARAMS)


class Encoder:
    def __init__(self, path, tok, batch):
        import torch
        from transformers import AutoModel
        self.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(str(path), local_files_only=True).eval().to(self.device)
        require(self.model.config.hidden_size == 384, "unexpected hidden size")
        self.cls, self.sep, self.pad = (tok.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]"))
        self.batch = batch

    def __call__(self, items):
        import torch
        out = np.empty((len(items), 384), dtype=np.float32)
        order = sorted(range(len(items)), key=lambda i: len(items[i]["token_ids"]))
        with torch.inference_mode():
            for pos in range(0, len(order), self.batch):
                ix = order[pos:pos+self.batch]
                seq = [[self.cls, *items[i]["token_ids"], self.sep] for i in ix]
                width = max(map(len, seq))
                require(width <= 512, "truncation forbidden")
                x = torch.tensor([s + [self.pad]*(width-len(s)) for s in seq], device=self.device)
                mask = torch.tensor([[1]*len(s) + [0]*(width-len(s)) for s in seq], device=self.device)
                cls = self.model(input_ids=x, attention_mask=mask).last_hidden_state[:, 0]
                out[ix] = torch.nn.functional.normalize(cls.float(), dim=1).cpu().numpy()
        return out


def validate_vectors(x, count):
    require(x.shape == (count, 384) and x.dtype == np.float32, "wrong vector layout")
    require(np.isfinite(x).all() and np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5),
            "invalid vector values")


def shard(root, split, pid):
    require(split in PREP["splits"] and re.fullmatch(r"[\w.-]+", pid) and pid not in (".", ".."),
            "invalid paper key")
    return root / split / pid


def load_paper(root, split, pid):
    folder = shard(root, split, pid)
    manifest = json.loads((folder / "manifest.json").read_text())
    require(manifest["config"] == CONFIG, "stale configuration")
    for name in ("units.json", "dense.npy", "bm25.json"):
        require(sha(folder / name) == manifest["sha256"][name], "corrupt index")
    items = json.loads((folder / "units.json").read_text())
    require(all((u["split"], u["paper_id"], u["row"]) == (split, pid, i)
                for i, u in enumerate(items)), "cross-paper or row mismatch")
    require(manifest["chunk_ids"] == [u["chunk_id"] for u in items], "row mismatch")
    x = np.load(folder / "dense.npy", allow_pickle=False)
    validate_vectors(x, len(items))
    state = json.loads((folder / "bm25.json").read_text())
    if not items:
        require(state == {"status": "no_body_paragraphs"} and
                manifest.get("empty_paper") == [split, pid], "invalid empty shard")
        return [], x, None
    require(state["corpus_size"] == len(items) == len(state["doc_freqs"]), "sparse mismatch")
    bm = BM25Okapi.__new__(BM25Okapi)
    vars(bm).update(state)
    return items, x, bm


def build(root, split, pid, items, encode, *, empty_body=False):
    require((len(items) == 0) == empty_body, "unexpected empty body flag")
    require(all((u["split"], u["paper_id"]) == (split, pid) for u in items), "mixed paper")
    folder = shard(root, split, pid)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "manifest.json"
    if marker.exists():
        try:
            if load_paper(root, split, pid)[0] == items:
                return "cached"
        except (OSError, ValueError, KeyError, TypeError):
            pass
    x = np.empty((0, 384), dtype=np.float32) if empty_body else encode(items)
    validate_vectors(x, len(items))
    marker.unlink(missing_ok=True)
    (folder / "units.json").write_text(json.dumps(items, ensure_ascii=False))
    np.save(folder / "dense.npy", x, allow_pickle=False)
    state = {"status": "no_body_paragraphs"} if empty_body else vars(sparse(items))
    (folder / "bm25.json").write_text(json.dumps(state, allow_nan=False))
    hashes = {name: sha(folder / name) for name in ("units.json", "dense.npy", "bm25.json")}
    tmp = folder / "manifest.tmp"
    manifest = dict(config=CONFIG, sha256=hashes, chunk_ids=[u["chunk_id"] for u in items])
    if empty_body:
        manifest["empty_paper"] = [split, pid]
    tmp.write_text(json.dumps(manifest))
    tmp.replace(marker)
    loaded, saved, bm = load_paper(root, split, pid)
    if not empty_body:
        require(vars(bm) == vars(sparse(items)), "sparse round trip failed")
    require(loaded == items and np.array_equal(saved, x), "round trip failed")
    return "built"


def pilot(batch):
    require(batch > 0, "batch must be positive")
    path, tok = local_model()
    weights = path / "model.safetensors"
    digest = sha(weights)
    require(digest == weights.resolve().name, "weight checksum differs from cached blob")
    counts, storage, ids = Counter(), Counter(), []
    model = None
    setup = inference = 0.0

    def encode(items):
        nonlocal model, setup, inference
        if model is None:
            t = time.perf_counter()
            model = Encoder(path, tok, batch)
            setup = time.perf_counter() - t
        t = time.perf_counter()
        x = model(items)
        inference += time.perf_counter() - t
        return x

    for pid, rows in islice(papers("train"), 20):
        ids.append(pid)
        items = units(rows, tok)
        counts["paragraphs"] += len(rows)
        counts["empty"] += sum(not r["indexable"] for r in rows)
        counts["oversized"] += sum(r["needs_split"] for r in rows)
        counts["units"] += len(items)
        counts["content_tokens_including_overlap"] += sum(len(u["token_ids"]) for u in items)
        counts[build(OUT, "train", pid, items, encode)] += 1
        for f in shard(OUT, "train", pid).iterdir():
            storage[f.name] += f.stat().st_size
        print(pid, len(items))
    require(len(set(ids)) == 20 and counts["oversized"], "invalid pilot sample")
    elapsed = time.perf_counter() - START
    print(counts, elapsed)
    if counts["cached"]:
        print("Resumed run. Preserving first-build measurements.")
        return
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    parents = counts["paragraphs"] - counts["empty"]
    ratio = sum(s["paragraphs"] - s["empty"] for s in PREP["splits"].values()) / parents
    report = dict(config=CONFIG, weights_sha256=digest, device=model.device,
        platform=platform.platform(), python=platform.python_version(), batch_size=batch,
        versions={p: version(p) for p in ("torch", "numpy", "transformers", "tokenizers",
                                         "huggingface-hub", "rank-bm25")},
        sample="First 20 training papers in prepared file order", papers=ids,
        counts=counts, indexable_parents=parents, storage_bytes=storage,
        seconds=dict(total=elapsed, model_setup=setup, dense_inference=inference),
        peak_process_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
        estimated_full_seconds=setup + (elapsed - setup) * ratio,
        estimate_basis="Scale non-model-setup time by 79965 / pilot indexable parents; one model load.",
        validation="PASS: source hash, token counts, span coverage, unique IDs, row order, BM25 state, vector checks and file round trip")
    (OUT / "pilot-run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    pilot(parser.parse_args().batch_size)
