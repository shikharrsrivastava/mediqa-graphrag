import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from augment import aggregate, correct, preserve
from demo import generate
from evidence import collect
from grader import index, references
from stack import inputs
from tests.test_stack import dummy
from ties import decode, predict


class EvidenceTests(unittest.TestCase):
    def test_order_ties(self):
        s = np.array([0.55, 0.01, 0.55, 0.07, 0.9])
        for strength in (0, 4, 8, 100):
            y = decode(s, np.linspace(0, 1, 10), 0.1, strength)
            self.assertEqual(y[0], y[2])
            self.assertTrue(np.all(np.diff(y[np.argsort(s)]) >= 0))
        np.testing.assert_allclose(decode(s, np.ones(10), 0.1, 100), s.mean())

    def test_preserve(self):
        x = np.array([0.1, 0.1, 0.101, 1.0, 0.0])
        y = preserve(x, np.array([1, -0.2, -2, -1, 10]))
        for v in x, y:
            self.assertTrue(np.all((v >= 0) & (v <= 1)))
        np.testing.assert_array_equal(np.sign(x[:, None] - x), np.sign(y[:, None] - y))

    def test_cache(self):
        a = generate(0, 2)
        with TemporaryDirectory() as d:
            p = Path(d) / "mock.jsonl"
            collect(lambda pairs: np.tile([0.2, 0.3], (len(pairs), 1)), a, p, 16)
            ev = aggregate(a, p)
            self.assertEqual(set(ev), set(references(a)))
            p.write_text("")
            with self.assertRaises(ValueError):
                aggregate(a, p)

    def test_held_out_labels_ignored(self):
        a, b = generate(0, 6), generate(60, 2)
        models = dummy(b)
        train, held = inputs(dummy(a)), inputs(models)
        ev = {k: np.ones(6) * int(k[3][-1]) / 6 for k in references(a + b)}
        for fn, args in ((predict, ()), (correct, (ev,))):
            out = fn(train, held, models, index(a, True), *args)
            self.assertEqual(out, fn(train, held, models, index(a + b, True), *args))
            for pred in out.values():
                self.assertEqual(set(pred), set(held))
            with self.assertRaises(ValueError):
                fn(train, train, models, index(a, True), *args)
