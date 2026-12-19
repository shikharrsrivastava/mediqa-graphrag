import unittest

import numpy as np

from demo import generate
from grader import index
from offset import shrink
from stack import calibrate, estimate, inputs


def dummy(rows):
    scores = {k[:-1]: int(k[3][-1]) / 6 for k in index(rows)}
    return {
        name + suffix: scores
        for name in ("base", "both", "trees", "rich")
        for suffix in ("", "rel")
    }


class StackingTests(unittest.TestCase):
    def test_unseen_six_candidates(self):
        a, b = generate(0, 4), generate(90, 2)
        train = inputs(dummy(a))
        models = dummy(b)
        held = inputs(models)
        pred = estimate(train, held, index(a, True))
        self.assertEqual(pred, estimate(train, held, index(a + b, True)))
        models.update(pred)
        for selected in (True, False):
            rows = calibrate(b, models, selected)
            self.assertEqual(list(index(rows)), list(index(b)))
            self.assertTrue(all(0 <= r["value"] <= 1 for r in rows))

    def test_exact_ties(self):
        a = [dict(r, value=0.632) for r in generate(0, 1)]
        out = shrink(a, dict(en=0.5, zh=0.75))
        self.assertEqual(len({r["value"] for r in out}), 2)
        for v in {r["value"] for r in out}:
            for n in (3, 5, 6):
                self.assertEqual(np.std([v] * n), 0)
