import unittest
from types import SimpleNamespace

import numpy as np

from demo import generate
from evidence_search import choose
from grader import index, references
from graph_rank import preference, rank_fold
from stack import inputs
from tests.test_stack import dummy


class SearchTests(unittest.TestCase):
    def test_conflict_and_diversity(self):
        g = SimpleNamespace(src=[0, 0, 1], text=["a", "b", "c"])
        p = np.array([[0, 0.99], [0.9, 0], [0.3, 0]])
        args = (g, np.arange(3), np.ones(3), np.ones(3))
        self.assertEqual([r["passage"] for r in choose(*args, p)], ["a", "c"])
        p[1, 0] = np.nan
        with self.assertRaises(ValueError):
            choose(*args, p)

    def test_shared(self):
        self.assertEqual(preference({0: 1, 1: 1, 2: 0}, {1: 1, 2: 1}), -0.5)
        with self.assertRaises(ValueError):
            preference({1: 0}, {2: 1})

    def test_isolation(self):
        a, b = generate(0, 6), generate(60, 2)
        models = dummy(b)
        train, held = inputs(dummy(a)), inputs(models)
        ev = {k: np.ones(6) * int(k[3][-1]) / 6 for k in references(a + b)}
        out = rank_fold(train, held, models, index(a, True), ev)
        self.assertEqual(out, rank_fold(train, held, models, index(a + b, True), ev))
        for pred in out.values():
            self.assertEqual(set(pred), set(held))
        with self.assertRaises(ValueError):
            rank_fold(train, train, models, index(a, True), ev)
