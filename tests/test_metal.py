import unittest

import numpy as np

from alignment import align, opposite
from features import vectors
from graph_retrieval import EvidenceGraph
from mac_guard import GIB, check


class Limits(unittest.TestCase):
    def test_stops(self):
        check(0, 6 * GIB, 1, 0)
        for state in [
            (1, 6 * GIB, 1, 0),
            (2, 6 * GIB, 1, 0),
            (0, 3 * GIB, 1, 0),
            (0, 6 * GIB, 180, 0),
            (0, 6 * GIB, 1, 3 * GIB),
        ]:
            with self.assertRaises(RuntimeError):
                check(*state)

    def test_unguarded(self):
        with self.assertRaises(ValueError):
            vectors([], None, None, device="mps")

    def test_polarity(self):
        self.assertTrue(opposite("ankle pain", "pain is absent in the ankle"))
        self.assertTrue(opposite("发热", "没有发热"))
        self.assertFalse(opposite("fever", "the mother has no fever"))

    def test_weight(self):
        vec = {s: np.array([1.0, 0.0]) for s in ("fever", "no fever", "fever today")}
        g = EvidenceGraph([["no fever"], ["fever today"]], vec)
        x = align(g, ["fever"])
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(x[2], 0)
        self.assertAlmostEqual(x[0] + x[2], 1)

    def test_resume(self):
        import sqlite3

        from metal_batch import cached

        db = sqlite3.connect(":memory:")

        def run(pairs):
            return [(0.1, 0.8)] * len(pairs)

        def stop():
            raise RuntimeError("thermal")

        pairs = [("a", "b"), ("b", "a")]
        actual = cached(pairs, db, run, lambda: None)
        self.assertEqual(actual, cached(pairs, db, None, stop))
        self.assertEqual(len(actual), 2)
        with self.assertRaises(RuntimeError):
            cached([("x", "y")], db, run, stop)
        db.close()
