"""Offline, split-scoped paragraph retrieval. Run from the repository root."""
import argparse
import hashlib
import json
import math
import resource
import sys
from collections import Counter
from importlib.metadata import version
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

if __package__:
    from . import index_qasper as ix
else:
    import index_qasper as ix

CE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REV = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
METHODS = ("bm25", "dense", "hybrid", "rerank")
KS = (1, 3, 5, 10, 20)
SEED = 20261223
REPS = 10000
OUT = ix.OUT.parent / "retrieval"
PHASE4 = json.loads((ix.REPORT / "indexing.json").read_text())["full_corpus"]


FREEZE = json.loads((ix.REPORT / "phase5_freeze.json").read_text())


def verify_freeze():
    src = ix.Path(__file__).read_bytes()
    core = src[src.rindex(b"def rank("):src.rindex(b"def run(")]
    ix.require(hashlib.sha256(core).hexdigest() == FREEZE["algorithm_sha256"], "algorithm drift")
    cfg = FREEZE["config"]
    ix.require((CE, REV, SEED, REPS, ix.CONFIG, list(KS)) ==
               (cfg["ce"], cfg["revision"], cfg["seed"], cfg["replicates"],
                cfg["base"], FREEZE["cutoffs"]), "configuration drift")


def inputs(split="validation"):
    ix.require(split in ("validation", "test"), "invalid split")
    verify_freeze()
    digest = hashlib.sha256()
    for index_split in ix.PREP["splits"]:
        for folder in sorted((ix.OUT / index_split).iterdir()):
            if folder.is_dir():
                digest.update(f"{index_split}/{folder.name}/{ix.sha(folder/'manifest.json')}\n".encode())
    ix.require(digest.hexdigest() == PHASE4["validation"]["manifest_tree_sha256"], "index drift")
    path = ix.OUT.parent / f"prepared/{split}.questions.jsonl"
    ix.require(ix.sha(path) == ix.PREP["validation"]["sha256"][path.name], "question drift")
    with path.open() as f:
        qs = [q for q in map(json.loads, f) if q["primary_eligible"]]
    ix.require(len(qs) == len({q["question_id"] for q in qs}) == (745 if split == "validation" else FREEZE["test_eligible"]) and
               all(q["split"] == split for q in qs), "eligibility mismatch")
    return qs


def rank(scores, positions):
    return sorted(scores, key=lambda p: (-scores[p], positions[p]))


def parents(items, scores):
    best = {}
    for u, value in zip(items, scores, strict=True):
        p = u["paragraph_id"]
        best[p] = max(best.get(p, -math.inf), float(value))
    return best


def fusion(a, b):
    scores = Counter()
    for order in (a, b):
        for i, p in enumerate(order[:20], 1):
            scores[p] += 1 / (60 + i)
    return dict(scores)


def pair_ids(q, passage, cls, sep):
    ix.require(len(q) < 509, "question too long")
    kept = passage[:509-len(q)]
    return [cls, *q, sep, *kept, sep], len(passage)-len(kept)


class Models:
    def __init__(self):
        path, self.tok = ix.local_model()
        self.bge = ix.Encoder(path, self.tok, 1)
        ix.require(self.bge.device == "cpu", "use Phase 4 CPU environment")
        root = ix.Path(ix.snapshot_download(CE, revision=REV, local_files_only=True))
        self.ce = AutoModelForSequenceClassification.from_pretrained(
            str(root), local_files_only=True).eval()
        self.ct = ix.Tokenizer.from_file(str(root / "tokenizer.json"))
        self.ct.no_padding()
        self.ct.no_truncation()
        self.cls, self.sep, self.pad = (self.ct.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]"))
        self.weights = ix.sha(root / "model.safetensors")
        ix.require(self.weights == (root / "model.safetensors").resolve().name and
                   ix.sha(path / "model.safetensors") == PHASE4["build"]["weights_sha256"],
                   "model drift")

    def dense(self, question, matrix):
        ids = self.tok.encode(ix.PREFIX + question, add_special_tokens=False).ids
        query = self.bge([dict(token_ids=ids)])
        ix.validate_vectors(query, 1)
        return matrix @ query[0]

    @torch.inference_mode()
    def rerank(self, question, items):
        enc = self.ct.encode_batch([question] + [u["text"] for u in items], add_special_tokens=False)
        q = enc[0].ids
        pairs = [pair_ids(q, e.ids, self.cls, self.sep) for e in enc[1:]]
        scores = np.empty(len(items), dtype=np.float32)
        order = sorted(range(len(items)), key=lambda i: len(pairs[i][0]))
        for start in range(0, len(order), 16):
            idx = order[start:start+16]
            seqs = [pairs[i][0] for i in idx]
            width = max(map(len, seqs))
            ids = torch.tensor([s + [self.pad]*(width-len(s)) for s in seqs])
            mask = torch.arange(width)[None, :] < torch.tensor(list(map(len, seqs)))[:, None]
            types = (mask & (torch.arange(width) >= len(q)+2)).long()
            scores[idx] = self.ce(input_ids=ids, attention_mask=mask.long(),
                                  token_type_ids=types).logits[:, 0].numpy()
        return scores, [n for _, n in pairs]


def retrieve(method, question, corpus, models):
    items, matrix, bm = corpus
    pos = {u["paragraph_id"]: (u["section_index"], u["paragraph_index"]) for u in items}
    raw, orders = {}, {}
    for base in (("bm25", "dense") if method in ("hybrid", "rerank") else (method,)):
        raw[base] = (bm.get_scores(ix.terms(question)) if base == "bm25"
                     else models.dense(question, matrix))
        scores = parents(items, raw[base])
        orders[base] = rank(scores, pos)
    if len(orders) == 2:
        scores = fusion(orders["bm25"], orders["dense"])
    order = rank(scores, pos)[:20] if len(orders) == 2 else orders[method][:20]
    detail = {}
    if method == "rerank":
        candidates = set(order)
        children = [u for u in items if u["paragraph_id"] in candidates]
        logits, dropped = models.rerank(question, children)
        scores = parents(children, logits)
        order = rank(scores, pos)
        detail = dict(rows=[u["row"] for u in children], logits=logits, dropped=dropped)
    return order, scores, raw, detail


def metrics(order, gold):
    ix.require(bool(gold), "empty gold")
    hits = [int(p in gold) for p in order[:20]]
    result = {"MRR@20": 1/(hits.index(1)+1) if 1 in hits else 0.0}
    for k in KS:
        n = sum(hits[:k])
        dcg = sum(h/math.log2(i+2) for i, h in enumerate(hits[:k]))
        ideal = sum(1/math.log2(i+2) for i in range(min(k, len(gold))))
        result.update({f"Recall@{k}": n/len(gold), f"Precision@{k}": n/k,
                       f"Hit@{k}": float(n > 0), f"nDCG@{k}": dcg/ideal})
    return result


def combine(rows, fn):
    return {key: float(fn([r[key] for r in rows])) for key in rows[0]}


def bootstrap(records, mode):
    groups = {}
    for r in records:
        values = [r["methods"][m][mode]["Recall@5"] for m in METHODS]
        groups.setdefault(r["paper_id"], []).append(values)
    sizes = np.array([len(g) for g in groups.values()])
    totals = np.array([np.sum(g, axis=0) for g in groups.values()])
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(REPS//100):
        draws = rng.integers(len(groups), size=(100, len(groups)))
        means.append(totals[draws].sum(axis=1)/sizes[draws].sum(axis=1)[:, None])
    boot = np.vstack(means)
    observed = totals.sum(axis=0)/sizes.sum()
    return {f"{METHODS[a]}-{METHODS[b]}": dict(delta=float(observed[a]-observed[b]),
            ci95=np.percentile(boot[:, a]-boot[:, b], [2.5, 97.5]).tolist())
            for a, b in [(1, 0), (2, 0), (2, 1), (3, 2)]}


def evaluate(q, corpus, models, i):
    items = corpus[0]
    result = {}
    shift = i % 4
    traces = {}
    for method in METHODS[shift:] + METHODS[:shift]:
        start = perf_counter()
        order, scores, raw, detail = retrieve(method, q["question"], corpus, models)
        ms = (perf_counter()-start)*1000
        for base, values in raw.items():
            ix.require(np.isfinite(values).all(), "invalid score")
            if base in traces:
                ix.require(np.array_equal(traces[base], values), "non-repeatable retrieval")
            traces[base] = values
        if detail:
            traces["rerank"] = {row: (float(v), d) for row, v, d in zip(
                detail["rows"], detail["logits"], detail["dropped"], strict=True)}
        result[method] = dict(ms=ms, ranking=order, scores=[scores[p] for p in order])
    gold = {a["annotation_id"]: sorted({e["paragraph_ids"][0] for e in a["evidence"]})
            for a in q["annotations"] if a["complete"]}
    ix.require(len(gold) == sum(a["complete"] for a in q["annotations"]) > 0, "bad gold")
    domain = {u["paragraph_id"] for u in items}
    ix.require(all(set(g) <= domain for g in gold.values()), "foreign evidence")
    for res in result.values():
        rows = [metrics(res["ranking"], set(g)) for g in gold.values()]
        res.update(best=combine(rows, max), mean=combine(rows, np.mean))
    units = [dict(chunk_id=u["chunk_id"], paragraph_id=u["paragraph_id"],
                  bm25=float(traces["bm25"][j]), dense=float(traces["dense"][j]),
                  ce_logit=traces["rerank"].get(j, (None, None))[0],
                  dropped_tokens=traces["rerank"].get(j, (None, None))[1])
             for j, u in enumerate(items)]
    return dict(question_id=q["question_id"], paper_id=q["paper_id"], question=q["question"],
                split=q["split"], gold=gold, methods=result, units=units)


def summary(records):
    agg = {}
    for m in METHODS:
        results = [r["methods"][m] for r in records]
        ms = [r["ms"] for r in results]
        agg[m] = dict(ms=dict(mean=float(np.mean(ms)), median=float(np.median(ms)),
                              p95=float(np.percentile(ms, 95))),
                      **{mode: combine([r[mode] for r in results], np.mean)
                         for mode in ("best", "mean")})
    return agg


def run(pilot, split):
    ix.require(not pilot or split == "validation", "validation pilot only")
    folder = OUT / ("pilot" if pilot else split)
    ix.require(not folder.exists() or not any(folder.iterdir()), "existing run preserved")
    start = perf_counter()
    torch.set_num_threads(4)
    qs = inputs(split)
    if pilot:
        qs = qs[:12]
    versions = {p: version(p) for p in PHASE4["build"]["versions"]}
    ix.require(versions == PHASE4["build"]["versions"], "environment drift")
    t = perf_counter()
    models = Models()
    ix.require(models.weights == FREEZE["config"]["ce_sha256"] and
               versions == FREEZE["versions"], "frozen dependency mismatch")
    init = perf_counter()-t
    t = perf_counter()
    indexes = {pid: ix.load_paper(ix.OUT, split, pid)
               for pid in sorted({q["paper_id"] for q in qs})}
    load = perf_counter()-t
    t = perf_counter()
    for m in METHODS:
        retrieve(m, qs[0]["question"], indexes[qs[0]["paper_id"]], models)
    warm = perf_counter()-t
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    pairs = truncated = short = ties = 0
    t = perf_counter()
    with (folder / "results.tmp").open("x") as f:
        for i, q in enumerate(qs):
            r = evaluate(q, indexes[q["paper_id"]], models, i)
            print(json.dumps(r, allow_nan=False, ensure_ascii=False), file=f)
            pairs += sum(u["ce_logit"] is not None for u in r["units"])
            truncated += sum(bool(u["dropped_tokens"]) for u in r["units"])
            short += len(r["methods"]["bm25"]["ranking"]) < 20
            ties += len({u["bm25"] for u in r["units"]}) == 1
            del r["units"]
            records.append(r)
            if (i+1) % 100 == 0:
                print(i+1, round(perf_counter()-t, 2))
    loop = perf_counter()-t
    (folder / "results.tmp").replace(folder / "results.jsonl")
    report = dict(questions=len(records), papers=len(indexes), failures=0, versions=versions,
        config=dict(base=ix.CONFIG, ce=CE, revision=REV, ce_sha256=models.weights,
                    cpu_threads=4, ce_batch=16, ce_max_length=512, depth=20, rrf_k=60,
                    seed=SEED, replicates=REPS, split=split, pilot=pilot,
                    index_tree=PHASE4["validation"]["manifest_tree_sha256"],
                    questions_sha256=ix.PREP["validation"]["sha256"][f"{split}.questions.jsonl"]),
        complete_annotations=sum(len(r["gold"]) for r in records),
        multi=sum(len(r["gold"]) > 1 for r in records), short=short, bm25_constant=ties,
        pairs=pairs, truncated=truncated, metrics=summary(records),
        comparisons={mode: bootstrap(records, mode) for mode in ("best", "mean")},
        results_sha256=ix.sha(folder / "results.jsonl"))
    report["seconds"] = dict(initialization=init, index_loading=load, warmup=warm, loop=loop,
                             total=perf_counter()-start)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    report["peak_rss_bytes"] = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    report["cpu_seconds"] = usage.ru_utime + usage.ru_stime
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["seconds"], report["questions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    run(args.pilot, args.split)
