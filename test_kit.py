import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import judge
from demo import generate
from grader import (
    KEY,
    build,
    folds,
    index,
    merge,
    norm,
    references,
    render,
    subset,
    units,
    vote,
)


class Tests(unittest.TestCase):
    def setUp(self):
        self.data = generate(0, 5)

    def test_ignore_gold(self):
        a = build(self.data)
        b = build(
            [
                dict(r, value=42, rubric="hidden", problem_complexity="hidden")
                for r in self.data
            ]
        )
        for k in a:
            np.testing.assert_equal(a[k], b[k])

    def test_copy(self):
        for k, refs in references(self.data).items():
            self.assertNotIn(norm(k[2]), refs)

    def test_vote(self):
        self.assertEqual(vote({"a": 0, "b": 1, "c": 1}, {"a": 1, "b": 0}), 0)
        self.assertEqual(vote({"a": 0, "b": 0, "c": 1}, {"a": 1, "b": 1}), -1)
        with self.assertRaises(ValueError):
            vote({"a": 1}, {"b": 0})

    def test_groups(self):
        X = build(self.data)
        seen = set()
        for train, test in folds(X, 5, 2027):
            self.assertFalse(train & test or seen & test)
            seen.update(test)
            self.assertEqual({k[1] for k in subset(X, test)}, {"en", "zh"})
        self.assertEqual(len(seen), 5)

    def test_keys(self):
        out = render(self.data, dict.fromkeys(build(self.data), 0.5))
        self.assertEqual(list(index(self.data)), list(index(out)))
        self.assertEqual(set(out[0]), set(KEY) | {"value"})
        with self.assertRaises(ValueError):
            index(out + out)
        with self.assertRaises(ValueError):
            render(self.data, dict.fromkeys(build(self.data), np.nan))

    def test_no_refs(self):
        with self.assertRaises(ValueError):
            build([dict(self.data[0], reference=None)])

    def test_no_chaining(self):
        result = merge(
            [1, 2, 3], {1: 0.1, 2: 0.2, 3: 0.3}, {(2, 1): 1, (3, 1): -1, (3, 2): 1}, 0
        )
        self.assertEqual(result[1], result[2])
        self.assertNotEqual(result[1], result[3])

    def test_zh(self):
        self.assertEqual(len(units("红方块", "zh")), 3)

    def test_judge_cache(self):
        with tempfile.TemporaryDirectory() as d, patch("judge.call") as mock:
            mock.side_effect = lambda p: dict.fromkeys(p["format"]["required"], 0.6)
            path = Path(d) / "ratings.jsonl"
            judge.batch(self.data, "demo", path, 8192, limit=1)
            judge.batch(self.data, "demo", path, 8192, limit=1)
            self.assertEqual(mock.call_count, 1)
            with self.assertRaises(ValueError):
                judge.batch(self.data, "other", path, 8192)
            with self.assertRaises(ValueError):
                judge.check({"disagree": 3}, "en")


if __name__ == "__main__":
    unittest.main()
