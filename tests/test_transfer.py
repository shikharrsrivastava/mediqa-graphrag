import unittest

import numpy as np

from margin_eval import margin_features
from token_match import match
from transfer_ci import correlations
from transfer_folds import families, splits
from transfer_model import GAP, fit_one
from transfer_score import corr


class EvidenceTests(unittest.TestCase):
    def test_held_out_changes(self):
        feat = {}
        panel = {}
        rng = np.random.default_rng(0)
        for l, axes in GAP.items():
            for m in axes:
                keys = [
                    [(e, l, str(j), str(j), m) for j in range(3)] for e in range(10)
                ]
                for g in keys:
                    for k in g:
                        feat[k[:4]] = {"lex": rng.normal(size=3)}
                panel[l, m] = (keys, rng.integers(0, 3, size=(10, 3, 4)) * 0.5)

        def run():
            raw = fit_one(panel, feat, set(range(8)), {8, 9}, {"single": ("lex",)})
            return raw["single"]

        before = run()
        for _, y in panel.values():
            y[8:] = 1 - y[8:]
        self.assertEqual(before, run())
        self.assertEqual({k[0] for k in before}, {8, 9})

    def test_template_groups(self):
        data = [
            {
                "encounter_id": i,
                "candidate": f"example {i}",
                "reference": f"answer {i}",
                "lang": "en",
            }
            for i in range(12)
        ]
        data[0]["candidate"] = "Example-1"
        data[2]["reference"] = "ANSWER 1"
        fam = families(data)
        self.assertEqual(fam[0], fam[2])
        for tr, te in splits(data, 2027, True):
            self.assertFalse({fam[k] for k in tr} & {fam[k] for k in te})

    def test_negatives(self):
        keys = [("a", "en", "x", "1"), ("b", "en", "y", "2")]
        owners = np.array(["a", "b"] + ["c"] * 12)
        bank = {"en": (keys, owners, None)}
        own = np.array([owners == k[0] for k in keys])
        s = np.arange(28, dtype=float).reshape(2, 14)

        def get():
            return margin_features(
                bank, {"en": {"mean": (s, s[own].reshape(2, 1), own)}}, {"c"}
            )[keys[0]]["mean"]

        v = get()
        s[0, 1] = 1e6
        np.testing.assert_array_equal(v, get())

    def test_bootstrap(self):
        x = np.array([[0, 1, 1], [1, 0, 0.5], [0.5, 1, 0.5], [0, 0, 1]])
        y = np.array(
            [[0.8, 0.8, 0.9], [0.3, 0.4, 0.1], [0.1, 0.3, 0.7], [0.3, 0.3, 0.9]]
        )
        w = np.array([[1, 1, 1, 1], [0, 2, 1, 1], [2, 2, 0, 0]], float)
        truth = [
            corr(np.repeat(x, r, axis=0), np.repeat(y, r, axis=0))
            for r in w.astype(int)
        ]
        np.testing.assert_allclose(correlations(x, y, w), truth, atol=1e-10)

    def test_ranker_never_reads_held_ratings(self):
        from rank_transfer import ranker

        rng = np.random.default_rng(23)
        x = rng.normal(size=(14, 3, 6))
        y = rng.integers(0, 3, (14, 3, 4)) * 0.5
        prefs = rng.integers(-1, 2, (14, 3))
        tr = np.arange(14) < 11
        args = (x, tr, np.triu_indices(3, 1), prefs, y)
        expected = ranker(*args)
        prefs[~tr] *= -1
        y[~tr] = 1 - y[~tr]
        np.testing.assert_allclose(ranker(*args), expected)
        np.testing.assert_allclose(expected[0].sum(1), 0, atol=1.0e-12)

    def test_compiled_scores_against_explicit_repeats(self):
        import shutil
        import subprocess
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from cluster_stats import native, summarize

        if not shutil.which("c++"):
            self.skipTest("No C++ compiler")
        with TemporaryDirectory() as tmp:
            so = Path(tmp) / "stats.so"
            src = Path(__file__).resolve().parents[1] / "cluster_stats.cpp"
            subprocess.run(
                ["c++", "-std=c++11", "-shared", "-fPIC", str(src), "-o", str(so)],
                check=True,
            )
            w = np.array([[1, 1, 1], [0, 2, 2], [1, 0, 2]], int)
            x = np.array([[0, 0, 1], [1, 1, 0.5], [0, 0.5, 0.5]])
            y = np.array([[0.2, 0.2, 0.6], [0.4, 0.6, 0.4], [0.4, 0.2, 0.6]])
            z = native(so)(x, y, w)
            expanded = [
                corr(np.repeat(x, r, axis=0), np.repeat(y, r, axis=0)) for r in w
            ]
            np.testing.assert_allclose(z, expanded, atol=1e-10)
            self.assertEqual(summarize(z, z)["p"], 1.0)

    def test_reconcile_ties(self):
        from reconcile import merge

        blocks = [[(i, j) for j in range(3)] for i in range(2)]
        panel = {"example": (blocks,)}
        primary = dict(
            zip(
                [k for block in blocks for k in block],
                [0.5, 0.5, 0.5, 0.5, 0.5, 0.75],
                strict=True,
            )
        )
        other = dict(
            zip(
                [k for block in blocks for k in block],
                [0.25, 0.5, 0.75] * 2,
                strict=True,
            )
        )
        result = merge(panel, primary, other)
        self.assertEqual(result["replace"][(0, 0)], 0.25)
        self.assertEqual(result["replace"][(1, 0)], 0.5)
        self.assertEqual(result["pool"][(1, 0)], result["pool"][(1, 1)])
        self.assertTrue(all(set(v) == set(primary) for v in result.values()))

    def test_token_coverage(self):
        a = np.stack([np.eye(3)] * 2)
        v = match(a[:, :1], a)
        self.assertAlmostEqual(v[0], 1)
        self.assertAlmostEqual(v[6], 1 / 3)


if __name__ == "__main__":
    unittest.main()
