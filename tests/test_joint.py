import json
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from demo import generate
from experiment import grouped
from features import segments, semantic
from grader import build, key, write
from inspect_files import report
from joint import Cases, Judge, decode, fit, infer


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows = generate(0, 5)
        cls.x = build(cls.rows)
        cls.labels = {}
        for r in cls.rows:
            cls.labels.setdefault(key(r)[:-1], {})[r["rater_id"]] = r["value"]

    def test_aggregation_order(self):
        a = ("e", "en", "a", "x", "overall")
        b = ("e", "en", "b", "y", "overall")
        g = Cases({a: [1.0], b: [2.0]})
        hist, adv, pair = g.targets({a: {0: 0, 1: 1, 2: 0.5}, b: {0: 1, 1: 1}})
        np.testing.assert_allclose(hist[0], [1 / 3] * 3)
        np.testing.assert_allclose(adv, [-1 / 3, 1 / 2])
        self.assertEqual(pair.item(), 1)  # loss and tie votes split, hence EQUAL

    def test_pairs_reverse(self):
        g = Cases(self.x)
        net = Judge(g.x.shape[1]).eval()
        forward = net(g)[2]
        g.left, g.right = g.right, g.left
        self.assertTrue(torch.equal(forward, net(g)[2].flip(-1)))

    def test_decoder(self):
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        a = np.full((4, 4), -0.6)
        a[0, 1] = a[1, 0] = a[2, 3] = a[3, 2] = 0.9
        np.testing.assert_allclose(decode(scores, a), [0.15, 0.15, 0.85, 0.85])
        perm = [3, 0, 1, 2]
        np.testing.assert_allclose(
            decode(scores[perm], a[np.ix_(perm, perm)]), decode(scores, a)[perm]
        )

    def test_decoder_matches_exhaustive(self):
        rng = np.random.default_rng(12)
        for n in range(2, 7):
            s = np.sort(rng.random(n))
            g = rng.uniform(-0.9, 0.9, (n, n))
            g = (g + g.T) / 2

            def value(y):
                return sum(
                    g[i, j] - 0.05 for i, j in combinations(range(n), 2) if y[i] == y[j]
                ) - 2 * np.sum((s - y) ** 2)

            opts = []
            for split in range(1 << (n - 1)):
                blocks = np.split(s, [j for j in range(1, n) if split & (1 << (j - 1))])
                opts.append(
                    value(np.concatenate([np.repeat(b.mean(), len(b)) for b in blocks]))
                )
            self.assertAlmostEqual(value(decode(s, g)), max(opts))

    def test_repeatability(self):
        v = infer(fit(self.x, self.labels, epochs=2), self.x)
        w = infer(
            fit(self.x, self.labels, epochs=2), dict(reversed(list(self.x.items())))
        )
        self.assertEqual(v, w)

    def test_case_families(self):
        mapping = {i: i // 2 for i in range(10)}
        for train, test in grouped(mapping, 5, 2027):
            self.assertFalse({mapping[x] for x in train} & {mapping[x] for x in test})

    def test_directional_coverage(self):
        self.assertEqual(segments("甲。乙！"), ["甲。", "乙！"])
        a = semantic(
            "甲。", ["甲。乙！"], {"甲。": np.array([1, 0]), "乙！": np.array([0, 1])}
        )
        np.testing.assert_allclose(a[:2], [1.0, 0.5])

    def test_private_inspection(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x"
            rows = [
                dict(
                    self.rows[0],
                    candidate="secret_text",
                    encounter_id="secret_id",
                    secret_field="secret",
                )
            ]
            write(path, rows)
            r = report(path, path)
            self.assertNotIn("secret", json.dumps(r))
            self.assertEqual(r["system_only_keys"], 0)

    def test_identical_features_tie(self):
        model = fit(self.x, self.labels, epochs=2)
        one = next(iter(self.x.values()))
        x = {k: one for k in self.x if k[1] == "en" and k[4] == "overall"}
        t, raw = infer(model, x)
        self.assertEqual(len(set(t.values())), 1)
