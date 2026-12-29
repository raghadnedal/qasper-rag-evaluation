"""Read-back audit. No model calls or imports from the retrieval runner."""
import hashlib
import json
import math
import statistics
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/qasper"
OUT = DATA / "retrieval"
FREEZE = json.loads((ROOT / "research/qasper/phase5_freeze.json").read_text())
METHODS = ["bm25", "dense", "hybrid", "rerank"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def independent_metrics(order, evidence):
    # Look up the ranks of the reference paragraphs instead of scanning hit flags.
    positions = sorted(order.index(p)+1 for p in evidence if p in order)
    values = {"MRR@20": 1/positions[0] if positions else 0}
    for k in [1, 3, 5, 10, 20]:
        hits = [r for r in positions if r <= k]
        values[f"Precision@{k}"] = len(hits)/k
        values[f"Recall@{k}"] = len(hits)/len(evidence)
        values[f"Hit@{k}"] = int(bool(hits))
        gain = sum(1/math.log1p(r) for r in hits)
        ideal = sum(1/math.log1p(r) for r in range(1, min(k, len(evidence))+1))
        values[f"nDCG@{k}"] = gain/ideal
    return values


class HeldOut(unittest.TestCase):
    def test_protocol_and_preservation(self):
        for name, checksum in FREEZE["preserved_outputs"].items():
            self.assertEqual(sha(OUT / name), checksum)
        src = (ROOT / "src/evaluation/qasper_retrieval.py").read_bytes()
        core = src[src.index(b"\ndef rank(")+1:src.index(b"\ndef run(")+1]
        self.assertEqual(hashlib.sha256(core).hexdigest(), FREEZE["algorithm_sha256"])

    def test_saved_test_results(self):
        summary = json.loads((OUT / "test/summary.json").read_text())
        results = OUT / "test/results.jsonl"
        source = DATA / "prepared/test.questions.jsonl"
        self.assertEqual(sha(results), summary["results_sha256"])
        self.assertEqual(summary["config"], dict(FREEZE["config"], split="test",
                                                 questions_sha256=sha(source)))
        self.assertEqual(summary["versions"], FREEZE["versions"])
        aggregates = defaultdict(list)
        ids = set()
        previous = None
        with source.open() as sf, results.open() as rf:
            eligible = (q for q in map(json.loads, sf) if q["primary_eligible"])
            for q, r in zip(eligible, map(json.loads, rf), strict=True):
                pid = q["paper_id"]
                for field in ("paper_id", "question_id", "split", "question"):
                    self.assertEqual(q[field], r[field])
                ids.add(q["question_id"])
                if pid != previous:
                    stored = json.loads((DATA / "index/test" / pid / "units.json").read_text())
                    previous = pid
                units = r["units"]
                self.assertEqual([(u["chunk_id"], u["paragraph_id"]) for u in units],
                                 [(u["chunk_id"], u["paragraph_id"]) for u in stored])
                gold = {a["annotation_id"]: sorted({e["paragraph_ids"][0] for e in a["evidence"]})
                        for a in q["annotations"] if a["complete"]}
                self.assertEqual(r["gold"], gold)
                methods = r["methods"]
                self.assertEqual(set(methods["hybrid"]["ranking"]), set(methods["rerank"]["ranking"]))
                for m in METHODS:
                    scores = {}
                    if m == "hybrid":
                        for base in ("dense", "bm25"):
                            for rank, p in enumerate(methods[base]["ranking"], 1):
                                scores[p] = scores.get(p, 0) + 1/(60+rank)
                    else:
                        for u in units:
                            p = u["paragraph_id"]
                            if m == "rerank":
                                self.assertEqual(u["ce_logit"] is not None, p in methods["hybrid"]["ranking"])
                            v = u["ce_logit" if m == "rerank" else m]
                            if v is not None:
                                self.assertTrue(math.isfinite(v))
                                scores[p] = max(scores.get(p, -math.inf), v)
                    order = sorted(scores, key=lambda p: (-scores[p], *map(int, p.rsplit("_", 2)[1:])))[:20]
                    self.assertEqual(order, methods[m]["ranking"])
                    self.assertEqual([scores[p] for p in order], methods[m]["scores"])
                    values = [independent_metrics(order, g) for g in gold.values()]
                    for mode, reduce in [("best", max), ("mean", statistics.fmean)]:
                        for key in values[0]:
                            value = reduce(a[key] for a in values)
                            self.assertAlmostEqual(value, methods[m][mode][key], places=12)
                            aggregates[m, mode, key].append(value)
                    self.assertGreater(methods[m]["ms"], 0)
                    aggregates[m, "ms"].append(methods[m]["ms"])
        self.assertEqual(len(ids), 1094)
        for fields, values in aggregates.items():
            m, mode, *key = fields
            actual = summary["metrics"][m][mode]
            if mode == "ms":
                for k, v in zip(("mean", "median", "p95"), (statistics.fmean(values),
                                 statistics.median(values), np.percentile(values, 95))):
                    self.assertAlmostEqual(actual[k], v, places=10)
            else:
                self.assertAlmostEqual(actual[key[0]], statistics.fmean(values), places=12)

    def test_cluster_intervals(self):
        # Reconstruct bootstrap estimates as weighted sums of paired question differences.
        summary = json.loads((OUT / "test/summary.json").read_text())
        grouped = defaultdict(list)
        pairs = [("dense", "bm25"), ("hybrid", "bm25"),
                 ("hybrid", "dense"), ("rerank", "hybrid")]
        with (OUT / "test/results.jsonl").open() as f:
            for r in map(json.loads, f):
                methods = r["methods"]
                grouped[r["paper_id"]].append([
                    methods[a][mode]["Recall@5"] - methods[b][mode]["Recall@5"]
                    for mode in ("best", "mean") for a, b in pairs])
        self.assertEqual(len(grouped), summary["papers"])
        size = np.array([len(g) for g in grouped.values()])
        values = np.array([np.sum(g, axis=0) for g in grouped.values()])
        n = len(size)
        rng = np.random.default_rng(20261223)
        weights = np.stack([np.bincount(rng.integers(n, size=n), minlength=n)
                            for _ in range(10000)])
        intervals = np.percentile((weights @ values)/(weights @ size)[:, None],
                                  [2.5, 97.5], axis=0)
        for i, mode in enumerate(("best", "mean")):
            for j, (a, b) in enumerate(pairs):
                saved = summary["comparisons"][mode][f"{a}-{b}"]
                col = 4*i+j
                self.assertAlmostEqual(saved["delta"], values[:, col].sum()/size.sum(), places=12)
                np.testing.assert_allclose(saved["ci95"], intervals[:, col], atol=1e-12, rtol=0)
