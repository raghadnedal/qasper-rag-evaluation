import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from src.evaluation import qasper_generation as g


class Pilot(unittest.TestCase):
    def test_qasper(self):
        self.assertEqual(g.normalize(" The AnSwEr, a cat! "), "answer cat")
        self.assertEqual(g.scores("x x", ["x y"]), (.5, 0))
        self.assertEqual(g.scores("The cat!", ["dog", "cat"]), (1, 1))
        self.assertEqual(g.scores("", [""]), (0, 1))
        self.assertEqual(g.reference({"reference_answer":False}), "No")
        self.assertEqual(g.reference({"reference_answer":["x","y"]}), "x, y")

    def test_markers(self):
        clean, abstain, markers, valid = g.parse("No [S1] [S1] [S8] [S2,S3]", {"S1":"ok"})
        self.assertEqual((clean, abstain, len(markers), valid), ("No",False,3,["S1"]))
        self.assertTrue(g.parse("UNANSWERABLE.", {})[1])

    def test_blind(self):
        job = dict(question="q", sources={"S1":"text"}, references=["SECRET"],
                   method="SECRET", gold="SECRET", mapping={"S1":"SECRET"})
        for ans in (None,"No [S1]"):
            self.assertNotIn("SECRET",json.dumps(g.payload(job,ans)))

    def test_sample_budget_order(self):
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file(g.hf_hub_download("BAAI/bge-small-en-v1.5","tokenizer.json",
             revision=g.PREP["tokenizer_revision"],local_files_only=True))
        tok.no_truncation()
        tok.no_padding()
        tasks=g.jobs()
        self.assertEqual(len(tasks),100)
        self.assertEqual(len({j["question_id"] for j in tasks}),20)
        for j in tasks:
            self.assertEqual(list(j["sources"]),[f"S{i}" for i in range(1,6)])
            for t in j["sources"].values():
                self.assertLessEqual(len(tok.encode(t,add_special_tokens=False).ids),300)
        mapping, src=g.evidence(["p2","p1"],{"p1":"x","p2":"word "*500},tok)
        self.assertEqual(mapping["S1"]["paragraph_id"], "p2")
        self.assertTrue(mapping["S1"]["truncated"])
        self.assertEqual(src["S2"], "x")

    def test_judge(self):
        obj=dict(grounded=True,supported=["S1"],reason="word")
        self.assertEqual(g.check_judge(json.dumps(obj),["S1"]),obj)
        for bad in [dict(obj,grounded=1),dict(obj,supported=["S2"]),{},dict(obj,reason="")]:
            with self.assertRaises(ValueError):
                g.check_judge(json.dumps(bad),["S1"])

    def test_retry_and_cache(self):
        calls=[]
        def handler(req):
            calls.append(1)
            if len(calls)==1:
                return httpx.Response(429)
            return httpx.Response(200,json=dict(model=g.GEN,usage={"cost":.001},
                choices=[dict(message={"content":"answer"},finish_reason="stop")]))
        with tempfile.TemporaryDirectory() as d, patch.object(g,"OUT",Path(d)), \
                patch.object(g.time,"sleep"), httpx.Client(transport=httpx.MockTransport(handler)) as c:
            logs=[]
            for _ in range(2):
                self.assertEqual(g.request(c,"sample",{"model":g.GEN},logs.append)["text"],"answer")
            self.assertEqual(len(calls),2)
            self.assertEqual(len(logs),2)
            with self.assertRaises(ValueError):
                g.request(c,"sample",{"model":g.JUDGE},logs.append)


@unittest.skipUnless((g.OUT/"summary.json").exists(), "needs completed validation pilot")
class Audit(unittest.TestCase):
    def test_replay(self):
        events = list(map(json.loads, (g.OUT/"requests.jsonl").read_text().splitlines()))
        summary = json.loads((g.OUT/"summary.json").read_text())
        rows = list(map(json.loads, (g.OUT/"results.jsonl").read_text().splitlines()))
        self.assertEqual(len(rows),100)
        self.assertEqual(len({(r["question_id"],r["method"]) for r in rows}),100)
        self.assertEqual({r["method"] for r in rows},set(g.METHODS))
        self.assertLessEqual(summary["usd"],.50)
        def cached(key, body, validate=None):
            self.assertTrue((g.OUT/(key+".json")).exists())
            return g.request(None, key, body, self.fail, validate)
        for task, row in zip(g.jobs(), rows, strict=True):
            self.assertEqual(g.process(task,cached),row)
        summary.pop("run_seconds")
        self.assertEqual(g.aggregate(rows,events),summary)

    def test_no_support_credit_for_abstention_or_bad_output(self):
        job = dict(question_id="a",method="dense",question="q",sources={"S1":"x"},references=["x"])
        for answer, finish in [("UNANSWERABLE","stop"), ("x [S1]","length"), ("","stop")]:
            def fake(*args):
                return dict(text=answer,finish=finish,seconds=1,
                            usage=dict(prompt_tokens=2,completion_tokens=3,cost=0))
            row=g.process(job,fake)
            for field in ("grounded","validity","correctness","f1","em"):
                self.assertEqual(row[field],0)
