import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from claim_eval import one_fold
from claims import aggregate, load, match
from demo import generate
from evidence import uid
from grader import index, references, write
from leakage import audit
from stack import inputs
from tests.test_stack import dummy


class ClaimTests(unittest.TestCase):
    def test_bidirectional(self):
        vec = {"a": [1, 0], "b": [0.98, 0.2], "c": [0, 1]}
        f, b = match(["a"], ["b", "c"], vec)
        self.assertEqual(f, [("b", "a")])
        self.assertEqual(b, [("a", "b"), ("a", "c")])
        values = aggregate(
            f,
            b,
            {("b", "a"): [0.8, 0.1], ("a", "b"): [0.7, 0.2], ("a", "c"): [0.1, 0.2]},
        )
        np.testing.assert_allclose(values, [0.8, 0.8, 0.1, 0.1, 0.4, 0.1])

    def test_no_label_access(self):
        train, held = generate(0, 6), generate(12, 2)
        models = dummy(held)
        args = (inputs(dummy(train)), inputs(models), models)
        ev = {k: np.ones(6) * int(k[3][-1]) / 6 for k in references(train + held)}
        out = one_fold(*args, index(train, True), ev)
        self.assertEqual(out, one_fold(*args, index(train + held, True), ev))
        self.assertEqual(set(out), set(args[1]))
        with self.assertRaises(ValueError):
            one_fold(args[0], args[0], models, index(train, True), ev)

    def test_cache_integrity(self):
        rows = generate(0, 1)
        data = [[uid(k), [0.5] * 6] for k in references(rows)]
        with TemporaryDirectory() as t:
            path = Path(t) / "scores"
            write(path, data)
            self.assertEqual(set(load(rows, path)), set(references(rows)))
            with self.assertRaises(ValueError):
                load(generate(32, 1), path)

    def test_audit(self):
        a = dict(encounter_id="x", lang="en", candidate="An Answer.", reference="blue")
        b = dict(a, encounter_id="y", reference="an answer", candidate="red")
        self.assertFalse(audit([a, a]))
        self.assertEqual(audit([a, b])[("en", "candidate/reference")], {("x", "y")})

    def test_decision_rule(self):
        from decision import promote

        self.assertTrue(promote(0.005, 0.001, 0.0001))
        self.assertFalse(promote(0.00499, 0.01, 0.001))
        self.assertFalse(promote(0.01, 0, 0.001))
        self.assertFalse(promote(0.02, 0.01, 0))
        with self.assertRaises(ValueError):
            promote(0.01, np.nan, 0.001)
