import unittest

from demo import generate
from grader import key
from tie_transport import transfer


class TransportTest(unittest.TestCase):
    def test_stays_ordered(self):
        rows = generate(0, 3)
        for r in rows:
            r["value"] = 0.2 if int(key(r)[3][-1]) < 3 else 0.8
        out = transfer(rows, [dict(r, value=1 - r["value"]) for r in rows])
        levels = {r["value"]: s["value"] for r, s in zip(rows, out)}
        self.assertLess(levels[0.2], levels[0.8])
        self.assertTrue(
            all(levels[r["value"]] == s["value"] for r, s in zip(rows, out))
        )
