import unittest
import tempfile
from pathlib import Path
from demo import generate
from package_run import bundle


class Packaging(unittest.TestCase):
    def test_wrong_phase_size(self):
        rows = generate(0, 12)
        pred = [dict(r, value=int(r["candidate_author_id"][-1]) / 6) for r in rows]
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "attempt.zip"
            with self.assertRaisesRegex(ValueError, "Phase or row count"):
                bundle(rows, pred, pred, output, "test")
            self.assertFalse(output.exists())
