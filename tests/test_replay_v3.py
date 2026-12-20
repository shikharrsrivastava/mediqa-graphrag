import json
import sqlite3
import tempfile
import unittest
from contextlib import chdir, closing
from pathlib import Path

from clinical_graph import parse
from clinical_mlx import worker
from recover_v3 import build
from replay_v3 import extract, partition, read_only


class ReplayTest(unittest.TestCase):
    def test_end_to_end_overlay(self):
        with tempfile.TemporaryDirectory() as d, chdir(d):
            Path("private").mkdir()
            source = Path("private/clinical.sqlite")
            texts = ["no fever.", "no pain", "no rash."]
            worker(
                "extract",
                texts,
                lambda m, s: json.dumps(
                    [
                        [
                            {
                                "no fever.": "no fever",
                                "no pain": "pain",
                                "no rash.": "no rash.",
                            }[s],
                            "",
                            "symptom",
                            "",
                        ]
                    ]
                ),
            )
            pairs = [("a", "b"), ("c", "d"), ("b", "a")]
            worker("judge", pairs[:1], lambda *_: [0.1, 0.2])
            stats = build()
            before = source.read_bytes()
            fixes = json.loads(
                (Path("private/recovery-v1") / stats["overlay"]).read_text()
            )
            with closing(read_only(source)) as db:
                data = extract(db, texts, fixes)
                self.assertEqual(
                    [parse(s, data[s])[1] for s in texts], [True, False, True]
                )
                with self.assertRaises(ValueError):
                    extract(db, ["missing"], fixes)
                next(iter(fixes.values()))[0][0] = "fever."
                with self.assertRaises(ValueError):
                    extract(db, texts, fixes)
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute("DELETE FROM memo")
            extra = Path("new/private/clinical.sqlite")
            extra.parent.mkdir(parents=True)
            self.assertEqual(partition(source, extra, pairs)[1], pairs[1:])
            with chdir("new"):
                worker("judge", pairs[1:2], lambda *_: [0.3, 0.4])
            found, missing = partition(source, extra, pairs)
            self.assertEqual(missing, pairs[2:])
            self.assertEqual(found[pairs[1]], [0.3, 0.4])
            self.assertEqual(before, source.read_bytes())
