import tempfile
import unittest
from contextlib import chdir
from pathlib import Path

import numpy as np

from clinical_graph import parse, plan, summarize
from clinical_mlx import worker


class ClinicalTests(unittest.TestCase):
    def test_extract(self):
        a, ok = parse("no fever", '[["no fever","fever","symptom","no"]]')
        self.assertTrue(ok)
        self.assertEqual(a[0][1], "fever")
        for ans in ('[["fever","fever","symptom",""]]', "[]", "bad", "[null]"):
            a, ok = parse("no fever", ans)
            self.assertFalse(ok)
            self.assertEqual(a[0][0], "no fever")
        a, ok = parse("没有发热", '[["没有发热","发热","symptom","rash"]]')
        self.assertTrue(ok)
        self.assertEqual(a[0][-1], "")

    def test_four_sources(self):
        q = [("fever", "fever", "symptom", "")]
        d = [
            [("no fever", "fever", "symptom", "no")],
            q,
            [("ache", "ache", "symptom", "")],
            [("see doctor", "doctor", "treatment", "see")],
        ]
        v = {doc[0][0]: np.array([1.0, 0.0]) for doc in d}
        p, c, s = plan(q, d, v, "en")
        self.assertNotEqual(p["graph"], p["flat"])
        for arm in p.values():
            self.assertEqual(len(arm[0][1]), 4)
            cache = {(k, "fever"): [0.8, 0.1] for k in v}
            vals = summarize(arm, c, s, cache)
            self.assertAlmostEqual(vals[0], 0.8)
            self.assertEqual(len(vals), 13)
            cache["ache", "fever"] = [1, 1]
            with self.assertRaises(ValueError):
                summarize(arm, c, s, cache)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as t, chdir(t):
            Path("private").mkdir()

            def fake(mode, item):
                if item == "b":
                    raise RuntimeError
                return "ok"

            with self.assertRaises(RuntimeError):
                worker("extract", ["a", "b"], fake)
            self.assertEqual(worker("extract", ["a", "b"], lambda m, i: i), ["ok", "b"])
