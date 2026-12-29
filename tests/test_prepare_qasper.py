"""Synthetic boundary cases plus a read-back audit of the prepared corpus."""
import json
import unittest
from types import SimpleNamespace

from src.evaluation import prepare_qasper as prep


class Preparation(unittest.TestCase):
    def setUp(self):
        self.paper = {"id": "p", "full_text": {"section_name": ["Methods"],
                      "paragraphs": [["", "a b", "dup", "dup", "a  b", "long"]]}}
        class Tokenizer:
            def encode_batch(self, texts, add_special_tokens):
                assert not add_special_tokens
                return [SimpleNamespace(ids=range(n)) for n in [0, 510, 1, 1, 2, 511]]

        self.rows = prep.paragraphs(self.paper, "train", Tokenizer())
        self.index = prep.EvidenceIndex(self.rows, ["Methods"])

    def question(self, *sets):
        answers = [dict(unanswerable=e is None, yes_no=None if e is None else False,
                        evidence=e or []) for e in sets]
        ids = list(range(len(sets)))
        group = dict(annotation_id=ids, worker_id=ids, answer=answers)
        self.paper["qas"] = dict(question_id=["q"], question=["Why?"], answers=[group])
        return next(prep.questions(self.paper, "train", self.index))

    def test_positions_and_token_boundaries(self):
        self.assertFalse(self.rows[0]["indexable"])
        self.assertEqual(self.rows[1]["paragraph_id"], "p_0_1")
        self.assertFalse(self.rows[1]["needs_split"])
        self.assertTrue(self.rows[-1]["needs_split"])
        self.assertFalse(self.index.match("")["usable"])

    def test_mapping(self):
        match = self.index.match
        self.assertEqual(match("a b")["paragraph_ids"], ["p_0_1"])
        self.assertEqual(match("a   b")["paragraph_ids"], ["p_0_1", "p_0_4"])
        self.assertEqual(match("dup")["paragraph_ids"], ["p_0_2", "p_0_3"])
        self.assertEqual(match(" long ")["method"], "whitespace")
        for text, category in [("Methods", "heading"), ("FLOAT SELECTED: Figure 1", "figure"),
                               ("FLOAT SELECTED: Table 1", "table"), ("Long", "unmatched"),
                               ("dup", "ambiguous"), ("long", "paragraph")]:
            self.assertEqual(match(text)["category"], category)

    def test_annotations_and_boolean(self):
        q = self.question(["long", "Methods"], ["a b"])
        self.assertTrue(q["primary_eligible"])
        self.assertEqual([a["complete"] for a in q["annotations"]], [False, True])
        self.assertIs(q["annotations"][0]["reference_answer"], False)
        self.assertEqual(prep.reference(dict(unanswerable=False, yes_no=True)), ("yes_no", True))

    def test_exclusions(self):
        for evidence in ([], [""], ["dup"], ["long", "unknown"], ["a b", "Methods"]):
            self.assertEqual(self.question(evidence)["eligibility"], "no_complete_evidence")
        self.assertEqual(self.question(None)["eligibility"], "unanswerable")
        self.assertEqual(self.question(["long"], None)["eligibility"], "mixed")
        self.assertFalse(self.question(["a b", "dup"], ["long", "Methods"])["primary_eligible"])

    def test_full_corpus(self):
        # validate checks global uniqueness, split disjointness, raw annotations,
        # all candidate locations, token flags and primary eligibility.
        ds, _ = prep.sources()
        result = prep.validate(ds)
        self.assertEqual(result, json.loads(prep.REPORT.read_text())["validation"])
        self.assertEqual(result["unique_papers"], 1585)
        self.assertEqual(result["unique_questions"], 5049)
        self.assertEqual(result["unique_paragraphs"], 81502)
