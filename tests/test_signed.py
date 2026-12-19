import unittest

import numpy as np

from mlx_probe import prompt
from signed_check import stats
from signed_graph import SignedGraph, clauses, correct, relation, select, summarize


class SignedTests(unittest.TestCase):
    def test_contrast(self):
        self.assertEqual(clauses("pain but no fever"), ["pain", "no fever"])
        self.assertEqual(clauses("有疼痛但是没有发烧"), ["有疼痛", "没有发烧"])
        self.assertEqual(clauses("2.5 mg; no fever"), ["2.5 mg", "no fever"])

    def test_match(self):
        self.assertEqual(
            relation(
                "the right ankle is painful.", "pain is absent in the right ankle."
            ),
            "opposes",
        )
        self.assertEqual(relation("左脚肿胀", "左脚没有肿胀"), "opposes")
        self.assertEqual(relation("pain", "pain"), "matches")
        self.assertEqual(relation("pain is improving", "pain is worsening"), "opposes")
        self.assertEqual(relation("fever", "no fever yesterday"), "scope")
        self.assertEqual(relation("fever", "if fever develops"), "scope")
        self.assertEqual(relation("left ankle pain", "no right ankle pain"), "scope")
        self.assertEqual(relation("no fever", "father has fever"), "scope")
        self.assertEqual(relation("no fever", "the wound is dry"), "unknown")

    def test_adjustment(self):
        np.testing.assert_allclose(correct([0.8, 0.1], "opposes"), [0.1, 0.8])
        np.testing.assert_allclose(correct([0.1, 0.8], "opposes"), [0.1, 0.8])
        np.testing.assert_allclose(correct([0.8, 0.1], "unknown"), [0.8, 0.1])
        np.testing.assert_allclose(correct([0.8, 0.1], "scope"), [0.2, 0.025])

    def test_graph(self):
        docs = [["left knee pain", "pain"], ["no left knee pain"], ["right knee pain"]]
        q = ["left knee pain"]
        g = SignedGraph(docs, {t: np.array([1.0, 0.0]) for doc in docs for t in doc})
        self.assertEqual(g.transition[0, 3], 0)
        self.assertTrue(g.transition[0, 2] > 0)
        np.testing.assert_allclose(g.transition.sum(1), 1)
        self.assertEqual(g.support[0], 1 / 3)
        plan = g.plan_signed(q)
        ids, l, _sim, r = plan
        idx, w, _p = select(ids[0], l[0], r[0], np.tile([0.8, 0.1], (3, 1)))
        self.assertEqual(set(g.src[idx]), {0, 1})
        self.assertAlmostEqual(w.sum(), 1.0)
        x = summarize(g, q, plan, {(s, q[0]): [0.8, 0.1] for s in g.text}, True)
        self.assertTrue(all(0 <= i <= 1 for i in x))

    def test_label_mapping(self):
        self.assertEqual(
            stats(np.tile([[1, 0], [0, 1], [0, 0], [0, 0], [0, 0]], (16, 1, 1)))[
                "correct"
            ],
            80,
        )
        with self.assertRaises(ValueError):
            stats(np.zeros((15, 5, 2)))
        self.assertIn("A = supported", prompt("a", "b")[0]["content"])

    def test_disagreement(self):
        from signed_query import explain, verdict

        a = {"interpretation": verdict([0.9, 0.05])}
        b = {"interpretation": verdict([0.07, 0.8])}
        c = {"interpretation": verdict([0.1, 0.1])}
        self.assertIn("Conflicting", explain([a, b]))
        for records in ([], [a], [a, c], [c, c]):
            self.assertIn("Insufficient", explain(records))
        self.assertIn("support", explain([a, a]))
        self.assertIn("contradict", explain([b, b]))
