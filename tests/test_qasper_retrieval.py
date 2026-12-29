import math
import unittest
from unittest.mock import Mock

import numpy as np
from src.evaluation import qasper_retrieval as qr


class Retrieval(unittest.TestCase):
    def test_manual_scores(self):
        m = qr.metrics(["x", "a"], {"a", "b"})
        self.assertEqual(m["Hit@1"], 0)
        self.assertEqual(m["Hit@3"], 1)
        self.assertEqual(m["Recall@5"], .5)
        self.assertEqual(m["Precision@5"], .2)
        self.assertEqual(m["MRR@20"], .5)
        self.assertAlmostEqual(m["nDCG@3"], 1/(1+math.log2(3)))
        self.assertEqual(qr.metrics(list(range(21)), {20})["MRR@20"], 0)

    def test_metric_specific_max(self):
        rows = [qr.metrics(["a","b","c"], gold) for gold in ({"a","d"}, {"b","c"})]
        self.assertEqual(qr.combine(rows, max)["MRR@20"], 1)
        self.assertEqual(qr.combine(rows, max)["Recall@3"], 1)
        self.assertEqual(qr.combine(rows, np.mean)["Recall@3"], .75)

    def test_parent_and_reranker(self):
        items = [dict(paragraph_id=p, section_index=0, paragraph_index=i)
                 for p, i in [("z", 0), ("z", 0), ("a", 1)]]
        for j, item in enumerate(items):
            item["row"] = j
        bm, models = Mock(), Mock()
        bm.get_scores.return_value = models.dense.return_value = [1, 4, 4]
        models.rerank.return_value = ([2, 5, 3], [0]*3)
        corpus = items, None, bm
        for method in qr.METHODS:
            order, scores, _, _ = qr.retrieve(method, "q", corpus, models)
            self.assertEqual(order, ["z", "a"])
        self.assertEqual(scores["z"], 5)
        self.assertEqual(models.rerank.call_args.args[1], items)

    def test_depth_and_truncation(self):
        f = qr.fusion(list(range(21)), [1])
        self.assertNotIn(20, f)
        self.assertAlmostEqual(f[1], 1/62 + 1/61)
        ids, dropped = qr.pair_ids([4]*10, [5]*510, 1, 2)
        self.assertEqual((len(ids), dropped, ids[-1]), (512, 11, 2))

    def test_paired_bootstrap(self):
        rows = [dict(paper_id=p, methods={m: {"best": {"Recall@5": int(m=="dense" and p=="a")}}
                for m in qr.METHODS}) for p in "aab"]
        b = qr.bootstrap(rows, "best")
        self.assertEqual(b["dense-bm25"]["delta"], 2/3)
        self.assertEqual(b["dense-bm25"]["ci95"], [0, 1])
        self.assertEqual(b["hybrid-bm25"]["ci95"], [0, 0])


class SavedValidation(unittest.TestCase):
    @unittest.skipUnless((qr.OUT / "validation/results.jsonl").exists(), "requires completed validation")
    def test_saved_rankings_and_metrics(self):
        import json
        folder = qr.OUT / "validation"
        summary = json.loads((folder / "summary.json").read_text())
        path = folder / "results.jsonl"
        self.assertEqual(qr.ix.sha(path), summary["results_sha256"])
        with path.open() as f:
            for q, r in zip(qr.inputs(), map(json.loads, f), strict=True):
                self.assertEqual((q["paper_id"], q["question_id"]), (r["paper_id"], r["question_id"]))
                self.assertEqual(r["gold"], {a["annotation_id"]: sorted({
                    e["paragraph_ids"][0] for e in a["evidence"]})
                    for a in q["annotations"] if a["complete"]})
                units = r["units"]
                self.assertTrue(all(u["chunk_id"].startswith(q["paper_id"] + "_") for u in units))
                rankings = {}
                for method in qr.METHODS:
                    if method == "hybrid":
                        scores = qr.fusion(rankings["bm25"], rankings["dense"])
                    else:
                        scores = {}
                        for u in units:
                            p = u["paragraph_id"]
                            if method == "rerank":
                                self.assertEqual(u["ce_logit"] is not None, p in rankings["hybrid"])
                                if p not in rankings["hybrid"]:
                                    continue
                            v = u["ce_logit" if method == "rerank" else method]
                            scores[p] = max(scores.get(p, -math.inf), v)
                    order = sorted(scores, key=lambda p: (-scores[p], *map(int, p.rsplit("_", 2)[1:])))[:20]
                    rankings[method] = order
                    result = r["methods"][method]
                    self.assertEqual(order, result["ranking"])
                    self.assertEqual([scores[p] for p in order], result["scores"])
                    self.assertGreater(result["ms"], 0)
                    vals = [qr.metrics(order, set(g)) for g in r["gold"].values()]
                    self.assertEqual(result["best"], qr.combine(vals, max))
                    self.assertEqual(result["mean"], qr.combine(vals, np.mean))


class SplitSelection(unittest.TestCase):
    def test_split_isolation_and_protected_outputs(self):
        val = qr.inputs("validation")
        test = qr.inputs("test")
        self.assertEqual((len(val), len(test)), (745, 1094))
        for key in ("question_id", "paper_id"):
            self.assertTrue({q[key] for q in val}.isdisjoint(q[key] for q in test))
        with self.assertRaisesRegex(ValueError, "existing run preserved"):
            qr.run(False, "validation")
