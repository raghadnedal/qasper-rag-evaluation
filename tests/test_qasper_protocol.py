import json
import unittest

from src.evaluation import qasper_protocol as p

g = p.g


class Protocol(unittest.TestCase):
    def test_config(self):
        self.assertEqual(json.loads(p.SPEC.read_text()), json.loads(json.dumps(p.proposal())))
        self.assertEqual(p.proposal()["generator"]["max_tokens"], 256)

    def test_reason(self):
        obj = dict(grounded=False, reason_code="proposed", basis=[], unsupported_claim=1, supported=[])
        def check(**changes):
            return p.verdict(json.dumps({**obj, **changes}), "No [S1]", {"S1": "possibly"})
        self.assertIn("proposal", check()["reason"])
        for change in [dict(grounded=True), dict(reason_code="supported"), dict(basis=["S1"]),
                       dict(unsupported_claim=0), dict(supported=["S1"])]:
            with self.assertRaises(ValueError):
                check(**change)

    def test_gap(self):
        a = dict(answer_type="yes_no", complete=True, evidence=[dict(paragraph_ids=["P"])])
        q = dict(paper_id="x", annotations=[dict(a, reference_answer=b) for b in (True, False)])
        j = dict(mapping={"S1": dict(paragraph_id="P")}, sources={"S1": "first"})
        p.annotate(j, q, {"P": dict(paper_id="x", text="first last", content_tokens=2)})
        self.assertEqual((j["retrieved"], j["supplied"], j["conflict"]), (1, 0, True))

    def test_bootstrap(self):
        rows = [dict(paper_id=i//2, question_id=i, method=m, conflict=i==2,
                     f1=int(i<2 and m=="dense")) for i in range(3) for m in g.METHODS]
        result = p.bootstrap(rows)["dense-bm25"]
        self.assertAlmostEqual(result["delta"], 2/3)
        self.assertEqual(result["ci95"], [0, 1])
        self.assertEqual(p.bootstrap(rows, True)["dense-bm25"]["ci95"], [1, 1])
        with self.assertRaises(ValueError):
            p.bootstrap(rows[:-1])

    @unittest.skipUnless((p.OUT/"summary.json").exists(), "local validation cache required")
    def test_offline_replay(self):
        for name, digest in {
            "results.jsonl":"3ae26d0f2544b698f9109518803834779959895d0155309b497bf2775da0036f",
            "summary.json":"76e695a6be2d8b0b25193dc791370e9d21d9b058e41c3a8c301d864726cd5881",
            "requests.jsonl":"f7f4999e38e9f216458203b53c576576a13a800e525aad23c3e30fc77351b4ec",
            "config.json":"8c321e4e6b1ec4f554876b106f688a16681ce72ff8223e4a3a0ad207f3cd779c"
        }.items():
            self.assertEqual(g.sha(g.OUT/name), digest)
        def call(key, body, validate=None):
            return g.request(None, key, body, self.fail, validate, cache_dir=p.OUT)
        rows = [p.evaluate(j, call) for j in p.tasks()]
        saved = json.loads((p.OUT/"summary.json").read_text())
        self.assertEqual(saved["spec_sha256"], g.sha(p.SPEC))
        self.assertEqual(saved["results_sha256"], g.sha(p.OUT/"results.jsonl"))
        self.assertEqual(rows, list(map(json.loads, (p.OUT/"results.jsonl").read_text().splitlines())))
        events = list(map(json.loads, (p.OUT/"requests.jsonl").read_text().splitlines()))
        for k, v in p.summarize(rows, events).items():
            self.assertEqual(v, saved[k])
