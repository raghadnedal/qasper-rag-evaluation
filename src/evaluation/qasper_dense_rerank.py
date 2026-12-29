"""Exploratory post hoc Dense + reranking. Only saved Dense pools are searched."""
import json
from importlib.metadata import version
from time import perf_counter

import numpy as np
import torch

if __package__:
    from . import qasper_retrieval as qr
else:
    import qasper_retrieval as qr

ix = qr.ix
OUT = qr.OUT / "exploratory_dense_rerank"
KEY = "dense_rerank"
HASHES = {"validation": qr.FREEZE["preserved_outputs"]["validation/results.jsonl"],
          "test": "8c8e0d72d30245e36ef0654865374b56e134fe89a4b9d756099bc65c237b8853"}


def paired(records, mode):
    groups = {}
    for r in records:
        methods = r["methods"]
        value = methods[KEY][mode]["Recall@5"]
        groups.setdefault(r["paper_id"], []).append(
            [value - methods[m][mode]["Recall@5"] for m in ("dense", "rerank")])
    totals = np.array([np.sum(g, axis=0) for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    rng = np.random.default_rng(qr.SEED)
    draws = []
    for _ in range(qr.REPS//100):
        sample = rng.integers(len(groups), size=(100, len(groups)))
        draws.append(totals[sample].sum(axis=1)/sizes[sample].sum(axis=1)[:, None])
    ci = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    return {m: dict(delta=float(totals[:, j].sum()/sizes.sum()), ci95=ci[:, j].tolist())
            for j, m in enumerate(("dense", "rerank"))}


def rerank(model, question, order, items, positions):
    start = perf_counter()
    pool = set(order)
    children = [u for u in items if u["paragraph_id"] in pool]
    logits, dropped = model.rerank(question, children)
    scores = qr.parents(children, logits)
    ranked = qr.rank(scores, positions)
    ms = 1000 * (perf_counter()-start)
    ix.require(len(ranked) == len(order) <= 20 and set(ranked) == pool, "candidate drift")
    units = [dict(chunk_id=u["chunk_id"], paragraph_id=u["paragraph_id"],
                  ce_logit=float(v), dropped_tokens=n)
             for u, v, n in zip(children, logits, dropped, strict=True)]
    return ranked, [scores[p] for p in ranked], units, ms


def run(split, model):
    start = perf_counter()
    questions = qr.inputs(split)
    source = qr.OUT / split / "results.jsonl"
    ix.require(ix.sha(source) == HASHES[split], "saved rankings changed")
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    items_by_id = {}
    for pid in sorted({q["paper_id"] for q in questions}):
        path = ix.shard(ix.OUT, split, pid)
        manifest = json.loads((path / "manifest.json").read_text())
        ix.require(ix.sha(path/"units.json") == manifest["sha256"]["units.json"], pid)
        items = json.loads((path/"units.json").read_text())
        ix.require(all(u["paper_id"] == pid and u["split"] == split for u in items), pid)
        items_by_id[pid] = items
    records = []
    truncated = pairs = 0
    with source.open() as f, (folder/"results.tmp").open("x") as out:
        for i, (q, original) in enumerate(zip(questions, map(json.loads, f), strict=True)):
            ix.require(all(original[k] == q[k] for k in ("split", "paper_id", "question_id", "question")),
                       "wrong source")
            items = items_by_id[q["paper_id"]]
            positions = {u["paragraph_id"]: (u["section_index"], u["paragraph_index"]) for u in items}
            dense = original["methods"]["dense"]
            args = (model, q["question"], dense["ranking"], items, positions)
            if i == 0:
                rerank(*args)  # untimed warmup as in Phase 5
            order, scores, units, ms = rerank(*args)
            pairs += len(units)
            truncated += sum(bool(u["dropped_tokens"]) for u in units)
            vals = [qr.metrics(order, set(g)) for g in original["gold"].values()]
            result = dict(ranking=order, scores=scores, dense_ms=dense["ms"], reranking_ms=ms,
                          estimated_total_ms=ms+dense["ms"], best=qr.combine(vals, max),
                          mean=qr.combine(vals, np.mean))
            for mode in ("best", "mean"):
                ix.require(result[mode]["Recall@20"] == dense[mode]["Recall@20"], "recall drift")
            row = {k: original[k] for k in ("split", "paper_id", "question_id", "question", "gold")}
            row.update(methods={KEY: result}, units=units, exploratory_post_hoc=True)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out)
            row.pop("units")
            row["methods"].update(dense=dense, rerank=original["methods"]["rerank"])
            records.append(row)
            if (i+1) % 200 == 0:
                print(split, i+1, round(perf_counter()-start, 2))
    results = [r["methods"][KEY] for r in records]
    summary = dict(exploratory_post_hoc=True, split=split, questions=len(records),
                   papers=len(items_by_id), source_sha256=HASHES[split], pairs=pairs,
                   truncated=truncated, config=qr.FREEZE["config"].copy(),
                   versions=qr.FREEZE["versions"], seed=qr.SEED, replicates=qr.REPS,
                   matched_pools_and_recall20=len(results))
    summary["config"].update(split=split, questions_sha256=ix.PREP["validation"]["sha256"][f"{split}.questions.jsonl"])
    for mode in ("best", "mean"):
        summary[mode] = dict(metrics=qr.combine([r[mode] for r in results], np.mean),
                             differences=paired(records, mode))
    for field in ("dense_ms", "reranking_ms", "estimated_total_ms"):
        x = [r[field] for r in results]
        summary[field] = dict(mean=float(np.mean(x)), median=float(np.median(x)),
                              p95=float(np.percentile(x, 95)))
    (folder/"results.tmp").replace(folder/"results.jsonl")
    summary.update(results_sha256=ix.sha(folder/"results.jsonl"), seconds=perf_counter()-start)
    (folder/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(split, summary["seconds"])


if __name__ == "__main__":
    qr.verify_freeze()
    for name, pinned in qr.FREEZE["versions"].items():
        ix.require(version(name) == pinned, name)
    torch.set_num_threads(4)
    encoder = qr.Models()
    ix.require(encoder.weights == qr.FREEZE["config"]["ce_sha256"], "reranker drift")
    for split in HASHES:
        folder = OUT / split
        if (folder/"summary.json").exists():
            prior = json.loads((folder/"summary.json").read_text())
            ix.require(ix.sha(folder/"results.jsonl") == prior["results_sha256"], "output drift")
            print("Preserving", split)
        else:
            ix.require(not folder.exists() or not any(folder.iterdir()), "partial output preserved")
            run(split, encoder)
