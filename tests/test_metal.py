import unittest

import numpy as np

from alignment import align, opposite
from features import vectors
from graph_retrieval import EvidenceGraph
from mac_guard import GIB, batches, check


class Limits(unittest.TestCase):
    def test_stops(self):
        for thermal, mem in [(2, 6 * GIB), (3, 6 * GIB), (0, GIB - 1)]:
            with self.assertRaises(RuntimeError):
                check(thermal, mem)

    def test_fair_continues(self):
        self.assertEqual(check(1, 6 * GIB), 4)
        self.assertEqual(check(0, 3 * GIB), 12)
        self.assertEqual(check(0, 6 * GIB), 24)

    def test_resizing_preserves_work(self):
        sizes = iter([24, 4, 4, 12, 12, 12])
        parts = list(batches(list(range(40)), lambda: next(sizes)))
        self.assertEqual(list(map(len, parts)), [24, 4, 12])
        self.assertEqual(sum(parts, []), list(range(40)))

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
