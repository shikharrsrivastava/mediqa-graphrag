import unittest
from itertools import product

import numpy as np
from scipy.stats import kendalltau, spearmanr

from agreement import bounds
from demo import generate
from grader import index
from panel_run import combine
from scoring import options


class PanelTests(unittest.TestCase):
    def test_projection_upper_bounds(self):
        y = np.array([[0, 1, 0], [1, 1, 0.5], [0.5, 0, 0], [0.5, 1, 1.0]])
        cap = bounds(y)
        for x in product(range(3), repeat=4):
            if len(set(x)) < 2:
                continue
            p = np.repeat(x, 3)
            measured = np.array(
                [
                    np.corrcoef(y.ravel(), p)[0, 1],
                    spearmanr(y.ravel(), p).statistic,
                    kendalltau(y.ravel(), p).statistic,
                ]
            )
            self.assertTrue(np.all(measured <= cap + 1e-10))

    def test_unanimous(self):
        np.testing.assert_allclose(bounds(np.array([[1, 1], [0, 0], [0.5, 0.5]])), 1)

    def test_group_centering(self):
        m = {}
        for n in ["base", "trees", "rich", "both"]:
            m[n] = np.array([[0.1, 0.3, 0.5], [0.6, 0.3, 0.6]])
            m[n + "rel"] = np.array([[0.2, 0.2, 0.2], [0.1, 0.2, 0.3]])
        v = dict(options(m))
        np.testing.assert_allclose(v["ensemblerank"].mean(1), m["base"].mean(1))
        np.testing.assert_allclose(v["ensemblerank"][0], [0.3] * 3)

    def test_bilingual_order(self):
        from panel_run import RECIPE

        rows = generate(100, 2)
        scores = {}
        for name in ["base", "rich", "both", "trees"]:
            scores[name] = scores[name + "rel"] = {
                k[:-1]: int(k[3][-1]) / 6 for k in index(rows)
            }
        out = combine(rows, scores, RECIPE)
        self.assertEqual(list(index(rows)), list(index(out)))
        self.assertEqual(
            dict(index(out)), dict(index(combine(rows[::-1], scores, RECIPE)))
        )
