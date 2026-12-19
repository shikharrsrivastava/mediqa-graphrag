import unittest

import numpy as np

from demo import generate
from focused import choose, match, plan, summarize
from focused_eval import pool
from focused_query import parse
from grader import index, references
from graph_retrieval import EvidenceGraph
from stack import inputs
from tests.test_stack import dummy


class Focused(unittest.TestCase):
    def test_tags(self):
        q = "the left foot is swollen."
        self.assertGreater(
            match(q, "no swelling on the left foot."),
            match(q, "the right hand is swollen."),
        )
        self.assertGreater(
            match("现在发烧。", "没有发热。"), match("现在发烧。", "如果发烧。")
        )

    def test_pool(self):
        a, b = generate(0, 6), generate(60, 2)
        models = dummy(b)
        tr, te = inputs(dummy(a)), inputs(models)
        ev = {k: np.ones(6) * int(k[3][-1]) / 6 for k in references(a + b)}
        out = pool(tr, te, models, index(a, True), ev)
        self.assertEqual(out, pool(tr, te, models, index(a + b, True), ev))
        self.assertEqual(set(out), set(te))
        with self.assertRaises(ValueError):
            pool(tr, tr, models, index(a, True), ev)

    def test_sources(self):
        qs, docs, num = parse(
            {
                "claim": "Fever.",
                "references": [
                    "fever.",
                    None,
                    "No fever. No fever. Pain.",
                    "Fever today.",
                    "Skin.",
                ],
            }
        )
        self.assertEqual(num, [3, 4, 5])
        g = EvidenceGraph(
            docs, {s: np.array([1.0, 0.0]) for d in docs + [qs] for s in d}
        )
        ids, l, sim = plan(g, qs)
        self.assertEqual(g.n, 4)
        self.assertEqual(sorted(g.src[ids[0]]), [0, 1, 2])
        self.assertTrue(np.isfinite(l).all())
        pred = {(s, qs[0]): [0.1, 0.8] for s in g.text}
        np.testing.assert_allclose(
            summarize(g, qs, (ids, l, sim), pred), [0.1, 0.1, 0.8, 0.8, 1, 1]
        )

    def test_refutation(self):
        idx, w = choose(
            np.arange(3), np.zeros(3), np.array([[0, 0], [0, 0.95], [0.90, 0]])
        )
        self.assertEqual(list(idx), [1, 2])
        self.assertAlmostEqual(sum(w), 1)
        with self.assertRaises(ValueError):
            choose(np.arange(2), np.zeros(2), np.array([[np.nan, 0.4], [0, 1]]))
