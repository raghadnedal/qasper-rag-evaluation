import tempfile
import unittest
from pathlib import Path

from src.evaluation import qasper_heldout as h
from src.evaluation import qasper_replay as r


class HeldOut(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(h.g.sha(h.FREEZE),
                         "b858e3dcb1c8419d9be1f45185eac2b294b8bab7a685ef78d95118f569273b18")
        self.assertEqual(h.config()["generations"],5470)

    def test_reservations(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"journal"
            ledger = h.Ledger(path,None)
            body = h.config()["generator"]
            ledger.append(dict(key="inflight",reserve=str(h.CAP-h.bound(body)/2)))
            resumed = h.Ledger(path,None)
            resumed.local.key = "new"
            with self.assertRaisesRegex(RuntimeError,"cap"):
                resumed.post("",body)
            resumed.log(dict(key="inflight",error="timeout"))
            self.assertEqual(resumed.spent,h.CAP-h.bound(body)/2)
            self.assertFalse(resumed.pending)

    def test_reconstruction(self):
        for ans in ("No","The a","Answer, answer","four", "x y y"):
            refs = ["yes","no","answer","y x"]
            self.assertEqual(r.independent(ans,refs),h.g.scores(ans,refs))

    def test_attempt_limit(self):
        with tempfile.TemporaryDirectory() as d:
            ledger = h.Ledger(Path(d)/"log",None)
            for _ in range(3):
                ledger.append(dict(key="x",reserve="0.01"))
                ledger.log(dict(key="x",usage=dict(cost=0.001)))
            ledger.local.key="x"
            with self.assertRaises(ValueError):
                ledger.post("",h.config()["judge"])
            self.assertEqual(str(ledger.spent),"0.003")
