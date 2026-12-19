import unittest

import numpy as np

from demo import generate
from graph_retrieval import ARMS, EvidenceGraph, concepts, sources


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.docs = [["fever", "fever", "skin"], ["has fever"], ["no fever"]]
        self.vec = {
            "fever": [1.0, 0.0],
            "has fever": [1.0, 0.0],
            "skin": [0.0, 1.0],
            "no fever": [1.0, 0.0],
        }
        self.g = EvidenceGraph(self.docs, self.vec)

    def test_concepts(self):
        self.assertEqual(concepts("发热"), concepts("fever"))
        self.assertIn("eczema", concepts("皮炎"))

    def test_distinct_support_and_disagreement(self):
        self.assertEqual(self.g.n, 4)
        self.assertAlmostEqual(self.g.support[0], 2 / 3)
        self.assertAlmostEqual(self.g.support[-1], 1 / 3)
        self.assertIn((3, "potential conflict", 0), self.g.triples)
        np.testing.assert_allclose(self.g.transition.sum(1), 1.0)

    def test_source_diversity(self):
        for m in ARMS:
            result = self.g.context(["fever"], m)[0][1]
            self.assertEqual(len({i for i, _ in result}), 2)
            self.assertTrue(all(s in self.docs[i] for i, s in result))
        with self.assertRaises(ValueError):
            self.g.retrieve(["fever"], "unknown")

    def test_input_fields(self):
        rows = generate(0, 2)
        self.assertEqual(
            sources(rows),
            sources(
                [dict(r, value=0, rubric="unused", problem_complexity=9) for r in rows]
            ),
        )
        self.assertEqual(sources(rows), sources(rows[::-1]))
        with self.assertRaises(ValueError):
            sources([dict(rows[0], reference=rows[0]["candidate"])])

    def test_rebuild_after_deletion(self):
        g = EvidenceGraph([self.docs[0], self.docs[2]], self.vec)
        self.assertAlmostEqual(g.support[0], 0.5)
        self.assertNotIn("has fever", g.text)
