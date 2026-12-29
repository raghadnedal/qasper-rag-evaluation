"""Offline pilot tests. Run after the 20 pilot shards exist."""
import json
import tempfile
import unittest
from itertools import islice
from pathlib import Path

import numpy as np
from src.evaluation import index_qasper as ix


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.tok = ix.local_model()
        cls.papers = list(islice(ix.papers("train"), 20))

    def test_coverage_and_metadata(self):
        seen = set()
        for pid, rows in self.papers:
            items = ix.units(rows, self.tok)
            self.assertEqual(items, ix.load_paper(ix.OUT, "train", pid)[0])
            self.assertEqual([u["row"] for u in items], list(range(len(items))))
            for r in rows:
                parts = [u for u in items if u["paragraph_id"] == r["paragraph_id"]]
                if not r["indexable"]:
                    self.assertFalse(parts)
                    continue
                self.assertTrue(parts)
                if r["content_tokens"] <= 510:
                    self.assertEqual(len(parts), 1)
                    self.assertEqual(parts[0]["text"], r["text"])
                tokens, text = [], ""
                for i, u in enumerate(parts):
                    self.assertNotIn(u["chunk_id"], seen)
                    seen.add(u["chunk_id"])
                    for k in ("paper_id", "section_name", "split", "paragraph_index", "section_index"):
                        self.assertEqual(u[k], r[k])
                    self.assertLessEqual(len(u["token_ids"]), 400 if r["needs_split"] else 510)
                    if i:
                        self.assertEqual(u["token_start"], len(tokens) - 80)
                        self.assertEqual(u["token_ids"][:80], tokens[-80:])
                    tokens.extend(u["token_ids"][80 if i else 0:])
                    self.assertLessEqual(u["char_start"], len(text))
                    text += u["text"][len(text)-u["char_start"]:]
                self.assertEqual(tokens, self.tok.encode(r["text"], add_special_tokens=False).ids)
                self.assertEqual(text, r["text"])
        self.assertEqual(len(seen), 1457)

    def test_boundaries(self):
        for n, expected in [(0, []), (510, [510]), (511, [400, 191]), (720, [400, 400])]:
            row = dict(text="word " * n, paragraph_id="p_1_1", indexable=n > 0,
                       content_tokens=n, needs_split=n > 510)
            self.assertEqual([len(x["token_ids"]) for x in ix.units([row], self.tok)], expected)

    def test_sparse_dense_and_isolation(self):
        for pid, _ in self.papers:
            items, x, bm = ix.load_paper(ix.OUT, "train", pid)
            self.assertTrue(all(u["paper_id"] == pid for u in items))
            self.assertEqual(vars(bm), vars(ix.sparse(items)))
            self.assertEqual(x.shape, (bm.corpus_size, 384))
            self.assertTrue(np.isfinite(x).all())
            np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        self.assertEqual(ix.terms("Self - Attention 41. 8"), ["self-attention", "41.8"])
        with self.assertRaises(FileNotFoundError):
            ix.load_paper(ix.OUT, "validation", self.papers[0][0])

    def test_invalid_vectors(self):
        for bad in (np.ones((1, 383)), np.zeros((1, 384)), np.full((1, 384), np.nan)):
            with self.assertRaises(ValueError):
                ix.validate_vectors(bad.astype(np.float32), 1)

    def test_resume_and_corruption(self):
        pid = self.papers[0][0]
        items, x, _ = ix.load_paper(ix.OUT, "train", pid)
        with tempfile.TemporaryDirectory() as tmp:
            args = (Path(tmp), "train", pid, items)
            self.assertEqual(ix.build(*args, lambda _: x), "built")
            self.assertEqual(ix.build(*args, self.fail), "cached")
            (ix.shard(*args[:3]) / "dense.npy").write_bytes(b"broken")
            self.assertEqual(ix.build(*args, lambda _: x), "built")
            with self.assertRaises(ValueError):
                ix.build(Path(tmp), "train", "wrong", items, self.fail)


class FullIndexChecks(unittest.TestCase):
    def test_zero_body_requires_explicit_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = (Path(tmp), "train", "1801.07804")
            with self.assertRaises(ValueError):
                ix.build(*args, [], self.fail)
            self.assertEqual(ix.build(*args, [], self.fail, empty_body=True), "built")
            items, x, bm = ix.load_paper(*args)
            self.assertEqual(items, [])
            self.assertEqual(x.shape, (0, 384))
            self.assertIsNone(bm)
            self.assertEqual(ix.build(*args, [], self.fail, empty_body=True), "cached")

    def test_bm25_round_trip_and_score_drift(self):
        from src.evaluation.validate_qasper_index import verify_bm25
        items = [{"text": text} for text in ["a b", "b c", "d"]]
        saved = ix.sparse(items)
        self.assertEqual(verify_bm25(items, saved), 4)
        saved.idf["a"] += 1
        with self.assertRaisesRegex(ValueError, "score mismatch"):
            verify_bm25(items, saved)

    def test_source_coverage_rejects_missing_overlap(self):
        from src.evaluation.validate_qasper_index import check_coverage
        _, tok = ix.local_model()
        rows = [dict(text="word " * 720, paragraph_id="p_0_1", indexable=True,
                     content_tokens=720, needs_split=True)]
        items = ix.units(rows, tok)
        check_coverage(rows, items, tok)
        items[1]["token_ids"][0] += 1
        with self.assertRaises(ValueError):
            check_coverage(rows, items, tok)
