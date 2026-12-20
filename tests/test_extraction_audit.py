import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from audit_extractions import audit, reason, recover
from clinical_graph import parse


class ExtractionAudit(unittest.TestCase):
    def test_respect_text(self):
        row = ["fever", "fever", "symptom", ""]
        for text in ["no fever", "fever now", "feverish", "fever 2.5"]:
            self.assertIsNone(recover(text, [row]))
        self.assertIsNone(
            recover("2.5 mg", [["2", "", "other", ""], ["5 mg", "", "other", ""]])
        )
        for text, rows in [
            ("fever.", [row]),
            ("fever", row),
            ("无发热。", [["无发热", None, "symptom", ""]]),
        ]:
            self.assertTrue(parse(text, json.dumps(recover(text, rows)))[1])

    def test_cache(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.db"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE memo(k TEXT,value TEXT)")
            for i in range(260):
                text = "private fake " + str(i)
                rows = [[text, "", "symptom", ""]]
                if i % 2:
                    text += "."
                raw = json.dumps(rows)
                self.assertEqual(
                    reason(text, rows) == "accepted by V3", parse(text, raw)[1]
                )
                db.execute(
                    "INSERT INTO memo VALUES (?,?)",
                    (json.dumps(["v", "extract", "task", text]), json.dumps(raw)),
                )
            db.execute(
                "INSERT INTO memo VALUES (?,?)",
                (json.dumps(["v", "judge", "task", "foo"]), "[]"),
            )
            db.commit()
            db.close()
            before = path.read_bytes()
            report = audit(str(path))
            self.assertEqual(before, path.read_bytes())
            self.assertNotIn("private fake", str(report))
            self.assertEqual(report["extractions"], 260)
            self.assertEqual(report["additional_total"], 130)
