import unittest

from calibrate import pool
from demo import generate
from grader import build, index, render


class RealFormat(unittest.TestCase):
    def test_empty_candidate(self):
        r = dict(generate(0, 1)[0], candidate="")
        self.assertEqual(len(build([r])), 1)
        self.assertEqual(
            render([r], dict.fromkeys(build([r]), 0.0))[0]["candidate"], ""
        )
        with self.assertRaises(ValueError):
            index([dict(r, candidate=None)])
        with self.assertRaises(ValueError):
            index([dict(r, rater_id="")])

    def test_pool(self):
        r = generate(0, 1)[0]
        rows = [
            dict(r, candidate_author_id=str(i), value=v)
            for i, v in enumerate([0.1, 0.15, 0.5])
        ]
        self.assertEqual([x["value"] for x in pool(rows, 0.095)], [0.125, 0.125, 0.5])


class LongInput(unittest.TestCase):
    def test_long_segment_preserves_content(self):
        from features import segments

        text = "甲" * 701
        parts = segments(text)
        self.assertEqual("".join(parts), text)
        self.assertLessEqual(max(map(len, parts)), 300)
