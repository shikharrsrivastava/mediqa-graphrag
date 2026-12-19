import unittest

import numpy as np

from blend import combine
from retrieval import describe, kernels
from screen import cluster


class RetrievalChecks(unittest.TestCase):
    def test_expert_permutation(self):
        k = ("1", "en", "a", "source")
        emb = {
            "a": np.array([1.0, 0.0]),
            "x": np.array([0.9, 0.4]),
            "y": np.array([0.8, 0.6]),
            "z": np.array([0.7, 0.7]),
        }
        for a, b in zip(
            describe(k, ["x", "y", "z"], emb), describe(k, ["z", "x", "y"], emb)
        ):
            np.testing.assert_allclose(a, b, atol=1e-8)
        self.assertTrue(np.isfinite(describe(k, ["z"], emb)[-1]).all())

    def test_isolated_training_kernel(self):
        keys = [(i, "en", "common phrase " + str(i), "x") for i in range(5)]
        x = {k: [i, i**2] for i, k in enumerate(keys)}
        d = [[np.array([i, i**2])] * 4 for i in range(5)]
        before = kernels(keys, set(range(4)), x, d)
        keys[-1] = (4, "en", "unrelated words", "y")
        x[keys[-1]] = [100, 200]
        d[-1] = [np.array([-99.0, 2.0])] * 4
        after = kernels(keys, set(range(4)), x, d)
        for name in before:
            np.testing.assert_allclose(before[name][:4, :4], after[name][:4, :4])

    def test_tier_boundaries(self):
        np.testing.assert_allclose(
            cluster(np.array([[0.12, 0.13, 0.29]]), 0.1), [[0.125, 0.125, 0.29]]
        )

    def test_blend_order(self):
        rows = [
            dict(
                encounter_id="a",
                lang="en",
                candidate=str(i),
                candidate_author_id=str(i),
                metric="overall",
                rater_id="r",
            )
            for i in range(3)
        ]
        models = {
            n + str(j): {
                ("a", "en", str(i), str(i), "overall"): i / 3 for i in range(3)
            }
            for n in ("graph", "lex", "retrieve")
            for j in [1, 5]
        }
        self.assertEqual(combine(rows, models), combine(rows, models, "no_graph"))
