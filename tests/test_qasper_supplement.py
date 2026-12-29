"""Independent read-back verification of the post hoc experiment, no inference."""
import json
import math
import statistics
import unittest
from collections import defaultdict

import numpy as np
from test_qasper_heldout import OUT, FREEZE, independent_metrics, sha


class Supplement(unittest.TestCase):
    def test_preserved(self):
        for name, expected in FREEZE["preserved_outputs"].items():
            self.assertEqual(sha(OUT / name), expected)
        self.assertEqual(sha(OUT / "test/results.jsonl"),
                         "8c8e0d72d30245e36ef0654865374b56e134fe89a4b9d756099bc65c237b8853")

    def test_validation(self):
        self.audit("validation", 745)

    def test_test(self):
        self.audit("test", 1094)

    def audit(self, split, n):
        folder = OUT / "exploratory_dense_rerank" / split
        report = json.loads((folder / "summary.json").read_text())
        self.assertEqual(report["results_sha256"], sha(folder / "results.jsonl"))
        self.assertEqual(report["source_sha256"], sha(OUT / split / "results.jsonl"))
        differences, metrics = defaultdict(list), defaultdict(list)
        ids = set()
        pairs = truncated = 0
        with (folder / "results.jsonl").open() as out, (OUT / split / "results.jsonl").open() as src:
            for original, row in zip(map(json.loads, src), map(json.loads, out), strict=True):
                for key in ("question", "question_id", "paper_id", "split", "gold"):
                    self.assertEqual(row[key], original[key])
                ids.add(row["question_id"])
                new = row["methods"]["dense_rerank"]
                dense = original["methods"]["dense"]
                self.assertCountEqual(new["ranking"], dense["ranking"])
                expected = [(u["chunk_id"], u["paragraph_id"]) for u in original["units"]
                            if u["paragraph_id"] in dense["ranking"]]
                self.assertEqual(expected, [(u["chunk_id"], u["paragraph_id"]) for u in row["units"]])
                scores = {}
                for u in row["units"]:
                    pairs += 1
                    truncated += u["dropped_tokens"] > 0
                    p = u["paragraph_id"]
                    self.assertTrue(math.isfinite(u["ce_logit"]))
                    scores[p] = max(scores.get(p, -math.inf), u["ce_logit"])
                order = sorted(scores, key=lambda p: (-scores[p], *map(int, p.rsplit("_", 2)[1:])))
                self.assertEqual(order, new["ranking"])
                self.assertEqual(new["scores"], [scores[p] for p in order])
                self.assertEqual(new["estimated_total_ms"], dense["ms"] + new["reranking_ms"])
                self.assertGreater(new["reranking_ms"], 0)
                refs = [independent_metrics(order, ref) for ref in row["gold"].values()]
                delta = []
                for mode, reduce in [("best", max), ("mean", statistics.fmean)]:
                    self.assertEqual(new[mode]["Recall@20"], dense[mode]["Recall@20"])
                    for key in refs[0]:
                        value = reduce(ref[key] for ref in refs)
                        self.assertAlmostEqual(new[mode][key], value, places=12)
                        metrics[mode, key].append(value)
                    for base in ("dense", "rerank"):
                        delta.append(new[mode]["Recall@5"] - original["methods"][base][mode]["Recall@5"])
                differences[row["paper_id"]].append(delta)
        self.assertEqual(len(ids), n)
        self.assertEqual((pairs, truncated), (report["pairs"], report["truncated"]))
        for (mode, key), values in metrics.items():
            self.assertAlmostEqual(report[mode]["metrics"][key], statistics.fmean(values), places=12)
        sizes = np.array([len(rows) for rows in differences.values()])
        totals = np.array([np.sum(rows, axis=0) for rows in differences.values()])
        rng = np.random.default_rng(20261223)
        k = len(sizes)
        weights = np.stack([np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(10000)])
        ci = np.percentile((weights @ totals)/(weights @ sizes)[:, None], [2.5, 97.5], axis=0)
        for j, mode in enumerate(("best", "mean")):
            for i, base in enumerate(("dense", "rerank")):
                saved = report[mode]["differences"][base]
                self.assertAlmostEqual(saved["delta"], totals[:, 2*j+i].sum()/n, places=12)
                np.testing.assert_allclose(ci[:, 2*j+i], saved["ci95"], atol=1e-12, rtol=0)
